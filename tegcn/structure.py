"""GI2Vec features for the topic graph observed before a cutoff."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from zlib import crc32

import networkx as nx
import numpy as np

from .config import INTERACTION_WEIGHTS, Config
from .data import Event


class TopicPrefix:
    """Accumulate event counts once as the cutoffs advance in time."""

    def __init__(self, events: list[Event]):
        self.events = events
        self.cursor = 0
        self.users: set[str] = set()
        self.pair_counts: Counter = Counter()
        self.user_counts: Counter = Counter()

    def advance(self, cutoff: int) -> None:
        while self.cursor < len(self.events) and self.events[self.cursor].observed_at < cutoff:
            event = self.events[self.cursor]
            self.cursor += 1
            self.users.update((event.source, event.target))
            if event.kind in INTERACTION_WEIGHTS and event.source != event.target:
                self.pair_counts[event.source, event.target, event.kind] += 1
                self.user_counts[event.source, event.kind] += 1
                self.user_counts[event.target, event.kind] += 1

    def relevance(self) -> dict[tuple[str, str], float]:
        """The numerator of the relevance weight counts interactions in one direction."""
        weights: Counter = Counter()
        for (source, target, kind), count in self.pair_counts.items():
            total = self.user_counts[source, kind] + self.user_counts[target, kind]
            weights[source, target] += INTERACTION_WEIGHTS[kind] * count / total
        return dict(weights)

    def symmetrised_graph(self, relevance: dict[tuple[str, str], float]) -> nx.Graph:
        """Add the directed weights in both directions to obtain B."""
        graph = nx.Graph()
        graph.add_nodes_from(sorted(self.users))
        undirected: Counter = Counter()
        for (source, target), weight in relevance.items():
            undirected[tuple(sorted((source, target)))] += weight
        graph.add_weighted_edges_from((a, b, w) for (a, b), w in sorted(undirected.items()))
        return graph


def louvain_labels(graph: nx.Graph, seed: int) -> dict[str, int]:
    """Assign each isolated node its own community."""
    if graph.number_of_edges() == 0:
        return {node: i for i, node in enumerate(graph)}
    groups = nx.community.louvain_communities(graph, weight="weight", seed=seed)
    return {node: index for index, group in enumerate(sorted(groups, key=min)) for node in group}


def walks(graph: nx.Graph, labels: dict[str, int], cfg: Config):
    """Yield weighted walks for one cutoff."""
    neighbours = {node: tuple(sorted(graph[node])) for node in graph}
    rng = np.random.default_rng(cfg.structure_seed)

    @lru_cache(maxsize=4096)
    def cumulative_scores(previous: str | None, current: str) -> np.ndarray:
        scores = []
        for candidate in neighbours[current]:
            bias = 1.0
            if previous is not None:
                if candidate == previous:
                    bias = 1.0 / cfg.p
                elif not graph.has_edge(previous, candidate):
                    bias = 1.0 / cfg.q
            community = 1.0 if labels[current] == labels[candidate] else cfg.rho
            scores.append(bias * graph[current][candidate]["weight"] * community)
        cumulative = np.cumsum(scores)
        return cumulative / cumulative[-1]

    nodes = tuple(graph)
    for _ in range(cfg.walks_per_node):
        for index in rng.permutation(len(nodes)):
            path = [nodes[index]]
            for _ in range(cfg.walk_length - 1):
                current = path[-1]
                if not neighbours[current]:
                    break
                previous = path[-2] if len(path) > 1 else None
                cdf = cumulative_scores(previous, current)
                next_index = int(np.searchsorted(cdf, rng.random(), side="right"))
                path.append(neighbours[current][next_index])
            yield path


def stable_hash(token: str) -> int:
    return crc32(token.encode("utf-8"))


@dataclass(frozen=True)
class Structure:
    labels: dict[str, int]
    rows: dict[str, int]
    embedding: np.ndarray


def align_embedding(embedding: np.ndarray, rows: dict[str, int], reference: Structure) -> np.ndarray:
    shared = [node for node in reference.rows if node in rows]
    if not shared:
        return embedding
    current = embedding[[rows[node] for node in shared]].astype(np.float64)
    previous = reference.embedding[[reference.rows[node] for node in shared]].astype(np.float64)
    covariance = current.T @ previous
    # Stabilise directions with few shared observations.
    scale = np.finfo(embedding.dtype).eps * np.linalg.norm(covariance)
    left, _, right = np.linalg.svd(covariance + scale * np.eye(len(covariance)))
    return embedding @ (left @ right).astype(embedding.dtype)


def gi2vec(graph: nx.Graph, labels: dict[str, int], node_ids: dict[str, int], cfg: Config,
           work_dir: Path, *, reference: Structure | None = None) -> Structure:
    """Fit Skip-gram at this cutoff and align to the previous embedding."""
    from gensim.models import Word2Vec
    from gensim.models.word2vec import LineSentence

    rows = {node: index for index, node in enumerate(graph)}
    if not rows:
        raise ValueError("GI2Vec requires at least one observed user.")
    with TemporaryDirectory(prefix="tegcn-walks-", dir=work_dir) as directory:
        corpus = Path(directory) / "walks.txt"
        with corpus.open("w", encoding="ascii", newline="\n") as stream:
            for path in walks(graph, labels, cfg):
                stream.write(" ".join(str(node_ids[node]) for node in path) + "\n")
        model = Word2Vec(sentences=LineSentence(str(corpus)), sg=1, min_count=1,
                         vector_size=cfg.embedding_dim, window=cfg.context_window,
                         workers=1, seed=cfg.structure_seed, hashfxn=stable_hash,
                         epochs=cfg.skipgram_epochs, negative=cfg.negative_samples)
    embedding = np.stack([model.wv[str(node_ids[node])] for node in rows]).astype(np.float32)
    if reference is not None:
        embedding = align_embedding(embedding, rows, reference)
    return Structure(labels, rows, embedding)
