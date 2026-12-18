"""Assign prepared Weibo samples to chronological splits and count the resulting partitions."""

import argparse
import json
from collections import Counter
from pathlib import Path

from tegcn.config import WINDOW_SECONDS
from tegcn.data import (
    SPLITS,
    Sample,
    chronological_splits,
    load_samples,
    require_chronological_splits,
    write_splits,
)


def summarize_splits(samples: list[Sample], assignments: dict[int, str]) -> dict:
    """Count samples and cutoffs for a validated chronological assignment."""
    cutoff_totals = Counter(assignments.values())
    sample_totals = Counter(assignments[sample.cutoff] for sample in samples)
    positive_totals = Counter(assignments[sample.cutoff] for sample in samples if sample.target > 0)
    return {
        "cutoffs": len(assignments),
        "samples": len(samples),
        "splits": {
            split: {
                "cutoffs": cutoff_totals[split],
                "samples": sample_totals[split],
                "positive_targets": positive_totals[split],
            }
            for split in SPLITS
        },
    }


def split_weibo(topic: str, sample_file: Path, output: Path) -> dict:
    """Write cutoff assignments and report the counts computed from the sample file."""
    samples = load_samples(sample_file)
    assignments = chronological_splits([sample.cutoff for sample in samples])
    require_chronological_splits(assignments)
    first = min(assignments)
    # Missing windows are allowed. Every retained cutoff must be on the same six-hour grid.
    if any((cutoff - first) % WINDOW_SECONDS != 0 for cutoff in assignments):
        raise ValueError("The prediction cutoffs do not share a six-hour grid.")

    counts = summarize_splits(samples, assignments)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_splits(output, samples, assignments)

    return {"topic": topic, **counts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topic", choices=("A", "B"), help="The Weibo topic in Section 5.1.")
    parser.add_argument("--samples", type=Path, help="Prepared samples.csv (default: data/TOPIC/samples.csv).")
    parser.add_argument("--output", type=Path, help="New manifest path (default: splits.csv beside the input).")
    args = parser.parse_args()
    sample_file = args.samples or Path("data") / args.topic / "samples.csv"
    output = args.output or sample_file.with_name("splits.csv")
    try:
        report = split_weibo(args.topic, sample_file, output)
    except (OSError, ValueError) as error:
        parser.exit(2, f"split_weibo: {error}\n")
    print(json.dumps(report, indent=2), flush=True)
    print(f"Wrote {output}.")


if __name__ == "__main__":
    main()
