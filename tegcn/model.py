"""Forward pass for a single cascade."""

import math
from collections import Counter
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import torch
from torch import nn

from .config import WINDOW_SECONDS, Config
from .data import Sample
from .emotion import polarisation_at_edges


@dataclass
class CascadeGraph:
    """Static inputs for one cascade at one cutoff, shared across training runs."""

    sample: Sample
    attributes: torch.Tensor
    topic_embedding: torch.Tensor | None
    topic_rows: torch.Tensor | None
    community_labels: np.ndarray
    means: np.ndarray
    interactions: list[tuple[int, int, int]]
    config: Config

    @cached_property
    def edges(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build and cache the edge weights used by the GCN."""
        pairs = sorted({tuple(sorted((i, j))) for i, j, _ in self.interactions})
        if not pairs:
            return torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long), torch.empty(0)
        source, target = np.asarray(pairs, dtype=np.int64).T
        # Compute polarisation weights for the observed edges.
        polar = polarisation_at_edges(self.means, self.community_labels[source], self.community_labels[target])
        pressure = 1 + self.config.gamma * polar

        # Apply time decay to each interaction on an edge.
        directed: Counter = Counter()
        for i, j, timestamp in self.interactions:
            age = self.sample.cutoff - timestamp
            directed[i, j] += math.exp(-self.config.lambda_t * age / WINDOW_SECONDS)

        # Compute degrees after symmetrising and applying polarisation weights.
        symmetric = np.fromiter(
            (directed[i, j] + directed[j, i] for i, j in pairs),
            dtype=np.float64, count=len(pairs),
        )
        weighted = symmetric * pressure
        row, col = np.concatenate((source, target)), np.concatenate((target, source))
        weights = np.tile(weighted, 2)

        degree = np.bincount(row, weights=weights, minlength=len(self.attributes))
        scale = np.sqrt(degree + self.config.degree_offset)
        denominator = scale[row] * scale[col]
        normalised = np.divide(weights, denominator, out=np.zeros_like(weights), where=denominator > 0)
        return torch.from_numpy(row), torch.from_numpy(col), torch.from_numpy(normalised.astype(np.float32))


class TEGCN(nn.Module):
    """Fuse features, aggregate on the temporal-emotional graph and pool nodes."""

    def __init__(self, attribute_dim: int, config: Config):
        super().__init__()
        self.use_structure_embedding = config.use_structure_embedding
        input_dim = attribute_dim + (config.embedding_dim if self.use_structure_embedding else 0)
        self.fuse = nn.Linear(input_dim, config.hidden_dim)
        self.layers = nn.ModuleList(nn.Linear(config.hidden_dim, config.hidden_dim, bias=False)
                                    for _ in range(config.layers))
        self.dropout = nn.Dropout(config.dropout)
        self.predictor = nn.Linear(config.hidden_dim, 1)

    def forward(self, graph: CascadeGraph) -> torch.Tensor:
        device = self.fuse.weight.device
        # Combine node attributes with structural embeddings when enabled.
        features = graph.attributes.to(device)
        if self.use_structure_embedding:
            if graph.topic_embedding is None or graph.topic_rows is None:
                raise ValueError("This model requires structural embeddings.")
            h = graph.topic_embedding[graph.topic_rows].to(device)
            features = torch.cat((features, h), dim=1)
        values = torch.relu(self.fuse(features))

        # Nodes without neighbours get a zero message sum.
        row, col, weight = (tensor.to(device) for tensor in graph.edges)
        for index, layer in enumerate(self.layers):
            messages = values[col] * weight[:, None]
            aggregate = torch.zeros_like(values).index_add(0, row, messages)
            values = torch.relu(layer(aggregate))
            if index + 1 < len(self.layers):
                values = self.dropout(values)

        # The pooled prediction is on the normalised target scale.
        return torch.relu(self.predictor(values.mean(dim=0))).squeeze(-1)
