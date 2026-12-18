"""Command-line entry points for preparing splits and running TE-GCN."""

import argparse
import logging
from pathlib import Path


TOPIC_LANGUAGES = {"A": "zh", "B": "zh", "C": "en", "D": "en"}


def make_splits(args: argparse.Namespace) -> None:
    from .data import chronological_splits, load_samples, require_chronological_splits, write_splits

    samples = load_samples(args.samples)
    split = chronological_splits([sample.cutoff for sample in samples])
    require_chronological_splits(split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_splits(args.output, samples, split)
    print(f"Wrote {len(split)} cutoff groups to {args.output}")


def train(args: argparse.Namespace) -> None:
    if args.dataset:
        args.data = Path("data") / args.dataset
        args.output = args.output or Path("outputs") / args.dataset
        args.language = args.language or TOPIC_LANGUAGES[args.dataset]
        manifest = args.data / "splits.csv"
        if args.split_file is None and manifest.is_file():
            args.split_file = manifest
    elif args.output is None:
        raise ValueError("Pass --output when using --data.")

    import torch

    from .config import Config
    from .data import load_topic, load_valence
    from .emotion import score_texts
    from .experiment import run_experiment

    cfg = Config.read(args.config)
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Use cpu, cuda or cuda:N as the device.")
    if device.type == "cuda" and (not torch.cuda.is_available() or
                                  (device.index is not None and device.index >= torch.cuda.device_count())):
        raise ValueError(f"CUDA device {device} is unavailable.")
    if args.threads is not None:
        if args.threads < 1:
            raise ValueError("--threads must be positive.")
        torch.set_num_threads(args.threads)
    if args.output.exists():
        raise ValueError("Choose a new output directory to preserve earlier runs.")

    data = load_topic(args.data, args.split_file, coverage_file=args.coverage)
    texts = [event for event in data.events
             if not event.target_only and event.text and event.observed_at < data.cutoffs[-1]]
    if args.valence_file:
        scores = load_valence(args.valence_file, {event.event_id for event in texts})
        valence_source = "precomputed"
    else:
        if args.language is None:
            raise ValueError("Pass --language zh or --language en with --bert-checkpoint.")
        scores = score_texts(texts, args.bert_checkpoint, args.language, str(device),
                             args.positive_index, args.negative_index)
        valence_source = f"frozen_bert_{args.language}"
    run_experiment(data, scores, cfg, device, args.output, valence_source)
    print(f"Saved predictions, metrics and splits to {args.output}")


def add_train_arguments(run: argparse.ArgumentParser) -> None:
    inputs = run.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--dataset", choices=tuple(TOPIC_LANGUAGES), help="Use the topic under data/.")
    inputs.add_argument("--data", type=Path, help="Custom directory with profiles, events and samples.")
    run.add_argument("--output", type=Path, help="New directory for results. Defaults to outputs/<dataset>.")
    run.add_argument("--split-file", type=Path, help="Optional explicit cutoff assignment CSV.")
    run.add_argument("--coverage", type=Path, help="Collection intervals CSV (default: coverage.csv in the topic folder).")
    run.add_argument("--config", type=Path, help="JSON overrides for model parameters, run settings and seeds.")
    run.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N.")
    run.add_argument("--threads", type=int, help="Optional number of CPU threads for PyTorch.")
    sentiment = run.add_mutually_exclusive_group(required=True)
    sentiment.add_argument("--valence-file", type=Path, help="CSV with event_id and precomputed valence.")
    sentiment.add_argument("--bert-checkpoint", type=Path, help="Local fine-tuned classifier and tokenizer.")
    run.add_argument("--language", choices=("zh", "en"), help="BERT language. Inferred when using --dataset.")
    run.add_argument("--positive-index", type=int, help="Output index for positive sentiment.")
    run.add_argument("--negative-index", type=int, help="Output index for negative sentiment.")
    run.set_defaults(handler=train)


def run_cli(parser: argparse.ArgumentParser) -> None:
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("gensim").setLevel(logging.WARNING)
    try:
        args.handler(args)
    except (OSError, ImportError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(2, f"tegcn: {error}\n")


def main() -> None:
    parser = argparse.ArgumentParser(prog="tegcn")
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("split", help="Export chronological cutoffs from an eligible sample manifest.")
    split.add_argument("--samples", type=Path, required=True, help="CSV with cascade_id, cutoff and target.")
    split.add_argument("--output", type=Path, required=True, help="New CSV for cutoff assignment.")
    split.set_defaults(handler=make_splits)
    add_train_arguments(commands.add_parser("train", help="Train and evaluate TE-GCN on one topic."))
    run_cli(parser)


if __name__ == "__main__":
    main()
