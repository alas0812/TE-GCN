"""TE-GCN hyperparameters."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

WINDOW_SECONDS = 6 * 60 * 60
INTERACTION_WEIGHTS = {"repost": 0.44, "comment": 0.33, "like": 0.23}


@dataclass(frozen=True)
class Config:
    hidden_dim: int = 128
    layers: int = 2
    dropout: float = 0.5
    alpha_s: float = 0.20
    gamma: float = 1.0
    lambda_t: float = 0.12
    lambda_reg: float = 5e-4
    embedding_dim: int = 128
    p: float = 1.0
    q: float = 2.0
    rho: float = 0.5
    walk_length: int = 80
    walks_per_node: int = 10
    context_window: int = 10
    learning_rate: float = 0.002
    epochs: int = 40
    batch_size: int = 4
    skipgram_epochs: int = 5
    negative_samples: int = 5
    structure_seed: int = 0
    seeds: tuple[int, ...] = tuple(range(10))
    use_structure_embedding: bool = True
    degree_offset: float = 0.0

    @classmethod
    def read(cls, path: Path | None) -> "Config":
        values = json.loads(path.read_text(encoding="utf-8-sig")) if path else {}
        if not isinstance(values, dict):
            raise ValueError("The configuration must be a JSON object.")
        if "seeds" in values:
            values["seeds"] = tuple(values["seeds"])
        cfg = cls(**values)
        if type(cfg.use_structure_embedding) is not bool:
            raise ValueError("use_structure_embedding must be true or false.")
        positive = (cfg.hidden_dim, cfg.layers, cfg.embedding_dim, cfg.walk_length,
                    cfg.walks_per_node, cfg.context_window, cfg.epochs, cfg.batch_size,
                    cfg.skipgram_epochs, cfg.negative_samples)
        if any(type(n) is not int or n < 1 for n in positive):
            raise ValueError("Layer, dimension, walk, batch and epoch counts must be positive integers.")
        real = (cfg.dropout, cfg.p, cfg.q, cfg.rho, cfg.learning_rate, cfg.alpha_s, cfg.gamma,
                cfg.lambda_t, cfg.lambda_reg, cfg.degree_offset)
        if any(type(n) not in (int, float) or not math.isfinite(n) for n in real):
            raise ValueError("Weighting, dropout and learning-rate parameters must be finite numbers.")
        if not (0 <= cfg.dropout < 1 and cfg.p > 0 and cfg.q > 0 and 0 < cfg.rho <= 1
                and cfg.learning_rate > 0
                and min(cfg.alpha_s, cfg.gamma, cfg.lambda_t, cfg.lambda_reg, cfg.degree_offset) >= 0):
            raise ValueError("Invalid weighting, dropout or learning-rate parameters.")
        seeds = (cfg.structure_seed, *cfg.seeds)
        if (not cfg.seeds or len(set(cfg.seeds)) != len(cfg.seeds)
                or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)):
            raise ValueError("Provide unique nonnegative 32-bit run seeds and a valid structure seed.")
        return cfg
