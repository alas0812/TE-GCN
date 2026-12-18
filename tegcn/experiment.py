"""Prepare cutoff features, train ten runs and evaluate the held-out split."""

import csv
import json
import logging
import random
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .config import WINDOW_SECONDS, Config
from .data import EventIndex, Sample, Scales, TopicData, observed_users, sensitivity, write_splits
from .emotion import CommunityValence
from .model import CascadeGraph, TEGCN
from .structure import TopicPrefix, gi2vec, louvain_labels

LOG = logging.getLogger(__name__)


def observation_cutoffs(prediction_cutoffs: list[int], first_event_time: int) -> Iterator[int]:
    """Yield the prediction cutoffs and any intervening windows needed for valence."""
    previous = min(first_event_time, prediction_cutoffs[0])
    for prediction in prediction_cutoffs:
        # Count back from the next prediction to stay on its six-hour grid.
        skipped = (prediction - previous - 1) // WINDOW_SECONDS
        start = prediction - max(0, skipped) * WINDOW_SECONDS
        yield from range(start, prediction + 1, WINDOW_SECONDS)
        previous = prediction


def prepare_graphs(data: TopicData, scores: dict[str, float], config: Config,
                   work_dir: Path) -> tuple[dict[str, list[CascadeGraph]], Scales]:
    observations = EventIndex(data.events)
    by_cutoff: dict[int, list[Sample]] = defaultdict(list)
    training_users: set[str] = set()
    for sample in data.samples:
        by_cutoff[sample.cutoff].append(sample)
        if data.split[sample.cutoff] == "train":
            training_users.update(observed_users(observations.cascade_before(sample)))
    scales = Scales.fit(data, training_users)

    # Keep the same node IDs across cutoffs. The graph uses only the prefix of events seen so far.
    node_ids = (
        {node: index for index, node in enumerate(sorted(data.profiles))}
        if config.use_structure_embedding else {}
    )
    prefix, valence = TopicPrefix(observations.events), CommunityValence()
    graphs: dict[str, list[CascadeGraph]] = defaultdict(list)
    community_events = embedding_events = -1
    structure = embedding = None
    cutoffs = data.cutoffs
    index = 0  # Count prediction cutoffs for the progress log.
    for cutoff in observation_cutoffs(cutoffs, observations.times[0]):
        prefix.advance(cutoff)
        if prefix.cursor != community_events:
            graph = prefix.symmetrised_graph(prefix.relevance())
            labels = louvain_labels(graph, config.structure_seed)
            community_events = prefix.cursor

        # A window with no prediction can still update the valence we carry forward.
        means = valence.update(labels, observations.between(cutoff - WINDOW_SECONDS, cutoff), scores)
        samples = by_cutoff.get(cutoff)
        if not samples:
            continue
        index += 1
        if index == 1 or index % 10 == 0 or index == len(cutoffs):
            LOG.info("Preparing cutoff %d/%d (%s).", index, len(cutoffs), data.split[cutoff])
        # Valence only needs the labels. Fit Skip-gram when a sample needs the embeddings.
        if config.use_structure_embedding and prefix.cursor != embedding_events:
            structure = gi2vec(graph, labels, node_ids, config, work_dir, reference=structure)
            embedding = torch.from_numpy(structure.embedding)
            embedding_events = prefix.cursor
        response = sensitivity(observations.between(cutoff - 6 * WINDOW_SECONDS, cutoff), config.alpha_s)
        for sample in samples:
            history = observations.cascade_before(sample)
            nodes = observed_users(history)
            if not nodes:
                raise ValueError(f"Cascade {sample.cascade_id!r} has no observed node before cutoff {cutoff}.")
            rows = {node: index for index, node in enumerate(nodes)}
            attributes = np.stack([scales.attributes(data.profiles[n], response.get(n, 0.0)) for n in nodes])
            interactions = [
                (rows[e.source], rows[e.target], e.timestamp)
                for e in history if e.kind != "post" and e.source != e.target
            ]
            topic_rows = torch.tensor([structure.rows[n] for n in nodes], dtype=torch.long) if structure else None
            graphs[data.split[cutoff]].append(CascadeGraph(
                sample, torch.from_numpy(attributes), embedding, topic_rows,
                np.asarray([labels[n] for n in nodes], dtype=np.int64),
                means, interactions, config,
            ))
    return dict(graphs), scales


def evaluate(predictions: np.ndarray, targets: np.ndarray, scales: Scales) -> dict[str, float | None]:
    """Compute MAE and RMSE in normalised units and MAPE in original units."""
    errors = predictions - (targets - scales.target_min) / scales.target_range
    mask = targets > 0
    raw = predictions * scales.target_range + scales.target_min
    mape = float(np.mean(np.abs((raw[mask] - targets[mask]) / targets[mask])) * 100) if mask.any() else None
    return {"mae": float(np.abs(errors).mean()), "rmse": float(np.sqrt(np.mean(errors**2))), "mape": mape}


def train_run(graphs: dict[str, list[CascadeGraph]], scales: Scales, config: Config,
              seed: int, device: torch.device) -> tuple[np.ndarray, dict]:
    """Fit on the training set and evaluate once after training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    order_rng = np.random.default_rng(seed)
    train, test = graphs["train"], graphs["test"]
    model = TEGCN(train[0].attributes.shape[1], config).to(device)
    with torch.no_grad():
        # Keep the output ReLU active at initialisation, even on tiny graphs.
        model.predictor.bias.fill_(0.1)
    optimiser = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    train_targets = torch.tensor([scales.target(g.sample.target) for g in train],
                                 dtype=torch.float32, device=device)
    started = perf_counter()
    model.train()
    for _ in range(config.epochs):
        order = order_rng.permutation(len(train))
        for start in range(0, len(order), config.batch_size):
            batch = order[start:start + config.batch_size]
            optimiser.zero_grad(set_to_none=True)
            predictions = torch.stack([model(train[i]) for i in batch])
            l2 = sum(parameter.square().sum() for parameter in model.parameters())
            loss = F.mse_loss(predictions, train_targets[batch.tolist()]) + config.lambda_reg * l2
            loss.backward()
            optimiser.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_seconds = perf_counter() - started
    started = perf_counter()
    model.eval()
    with torch.inference_mode():
        predictions = torch.stack([model(graph) for graph in test]).cpu().numpy()
    inference_seconds = perf_counter() - started
    if not np.isfinite(predictions).all():
        raise RuntimeError(f"Non-finite test predictions for seed {seed}.")
    targets = np.asarray([graph.sample.target for graph in test])
    metrics = evaluate(predictions.astype(np.float64), targets, scales)
    return predictions, {"seed": seed, **metrics, "training_seconds": training_seconds,
                         "inference_seconds": inference_seconds}


def run_experiment(data: TopicData, scores: dict[str, float], config: Config, device: torch.device,
                   output: Path, valence_source: str) -> None:
    """Export per-seed predictions and aggregate test metrics."""
    if output.exists():
        raise ValueError("Choose a new output directory to preserve earlier runs.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tegcn-run-", dir=output.parent) as directory:
        staged = Path(directory)
        started = perf_counter()
        graphs, scales = prepare_graphs(data, scores, config, staged)
        preparation_seconds = perf_counter() - started
        write_splits(staged / "cutoffs.csv", data.samples, data.split)
        runs = []
        with (staged / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("seed", "cascade_id", "cutoff", "target", "prediction",
                             "normalised_target", "normalised_prediction"))
            for seed in config.seeds:
                LOG.info("Training with seed %d.", seed)
                predictions, result = train_run(graphs, scales, config, seed, device)
                runs.append(result)
                for prediction, graph in zip(predictions, graphs["test"]):
                    sample, value = graph.sample, float(prediction)
                    writer.writerow((seed, sample.cascade_id, sample.cutoff, sample.target,
                                     value * scales.target_range + scales.target_min,
                                     scales.target(sample.target), value))
                print(json.dumps(result, allow_nan=False), flush=True)
        aggregate = {}
        for metric in ("mae", "rmse", "mape"):
            values = [run[metric] for run in runs if run[metric] is not None]
            aggregate[metric] = {"mean": mean(values) if values else None,
                                 "std": stdev(values) if len(values) > 1 else None, "runs": len(values)}
        summary = {"config": asdict(config), "valence_source": valence_source,
                   "samples": {split: len(items) for split, items in graphs.items()},
                   "preparation_seconds": preparation_seconds,
                   "train_target_min": scales.target_min, "train_target_scale": scales.target_range,
                   "runs": runs, "metrics": aggregate}
        (staged / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                            encoding="utf-8")
        staged.rename(output)
