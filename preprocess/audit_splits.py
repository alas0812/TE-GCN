"""Check a topic's sample and cutoff manifests without loading the raw data."""

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from tegcn.config import WINDOW_SECONDS
from tegcn.data import SPLITS, Sample, load_samples, read_rows, require_chronological_splits


def verify_sample_manifest(path: Path, samples: list[Sample], assignments: dict[int, str]) -> None:
    """Check that the combined export matches every sample and cutoff assignment."""
    expected = {(sample.cascade_id, sample.cutoff): (sample.target, assignments[sample.cutoff])
                for sample in samples}
    fields = ("cascade_id", "cutoff", "cutoff_utc", "target", "split", "source", "veracity")
    for line, row in enumerate(read_rows(path, fields), start=2):
        try:
            cutoff, target = int(row["cutoff"]), int(row["target"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path.name} row {line}: cutoff and target must be integers.") from error
        key = row["cascade_id"], cutoff
        if expected.pop(key, None) != (target, row["split"]):
            raise ValueError(f"{path.name} row {line}: duplicate sample or inconsistent target or split.")
        if row["cutoff_utc"] != datetime.fromtimestamp(cutoff, timezone.utc).isoformat():
            raise ValueError(f"{path.name} row {line}: UTC timestamp does not match the cutoff.")
        if not row["source"].strip() or not row["veracity"].strip():
            raise ValueError(f"{path.name} row {line}: source and veracity must be specified.")
    if expected:
        raise ValueError(f"{path.name} omits {len(expected)} sample(s).")


def audit_splits(topic_dir: Path, *, include_membership: bool = False) -> dict:
    """Check cutoff coverage and ordering, then count samples by partition."""
    samples = load_samples(topic_dir / "samples.csv")
    sample_counts = Counter(sample.cutoff for sample in samples)
    assignments: dict[int, str] = {}
    for line, row in enumerate(read_rows(topic_dir / "splits.csv", ("cutoff", "split")), start=2):
        try:
            cutoff = int(row["cutoff"])
            reported_count = int(row["sample_count"]) if "sample_count" in row else None
        except (TypeError, ValueError) as error:
            raise ValueError(f"splits.csv row {line}: cutoff and sample_count must be integers.") from error
        split = row["split"].strip()
        if cutoff in assignments:
            raise ValueError(f"splits.csv row {line}: cutoff {cutoff} is assigned more than once "
                             f"({assignments[cutoff]!r}, {split!r}).")
        if cutoff not in sample_counts:
            raise ValueError(f"splits.csv row {line}: cutoff {cutoff} has no samples.")
        if reported_count is not None and reported_count != sample_counts[cutoff]:
            raise ValueError(f"splits.csv row {line}: cutoff {cutoff} lists {reported_count} samples, "
                             f"but samples.csv contains {sample_counts[cutoff]}.")
        assignments[cutoff] = split

    missing = sample_counts.keys() - assignments.keys()
    if missing:
        raise ValueError(f"splits.csv omits {len(missing)} sample cutoff(s), starting with {min(missing)}.")
    require_chronological_splits(assignments)
    manifest = topic_dir / "sample_manifest.csv"
    if manifest.is_file():
        verify_sample_manifest(manifest, samples, assignments)
    report = {"directory": str(topic_dir), **summarize_splits(samples, assignments)}
    if include_membership:
        cascades_by_cutoff = defaultdict(list)
        for sample in samples:
            cascades_by_cutoff[sample.cutoff].append(sample.cascade_id)
        report["sampled_threads"] = sorted({sample.cascade_id for sample in samples})
        report["prediction_cutoffs"] = [
            {
                "cutoff": cutoff,
                "cutoff_utc": datetime.fromtimestamp(cutoff, timezone.utc).isoformat(),
                "target_end_utc": datetime.fromtimestamp(cutoff + WINDOW_SECONDS, timezone.utc).isoformat(),
                "split": split,
                "cascade_ids": sorted(cascades_by_cutoff[cutoff]),
            }
            for cutoff, split in sorted(assignments.items())
        ]
    return report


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


def compare_reference(report: dict, expected: dict) -> dict:
    """Compare observed totals with the four counts reported in Section 5.1."""
    test = report["splits"]["test"]
    actual = {
        "cutoffs": report["cutoffs"],
        "samples": report["samples"],
        "test_cutoffs": test["cutoffs"],
        "test_samples": test["samples"],
    }
    differences = {}
    for field, value in actual.items():
        reference_value = expected.get(field)
        if type(reference_value) is not int or reference_value < 0:
            raise ValueError(f"The reference requires a nonnegative integer for {field}.")
        if value != reference_value:
            differences[field] = {"expected": reference_value, "actual": value}
    return {"matches": not differences, "differences": differences}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topics", metavar="TOPIC_DIR", nargs="+", type=Path,
                        help="One or more directories containing samples.csv and splits.csv.")
    parser.add_argument("--reference", type=Path,
                        help="Compare counts with a JSON reference keyed by topic folder name.")
    parser.add_argument("--include-membership", action="store_true",
                        help="List sampled source IDs and their assigned UTC prediction cutoffs.")
    args = parser.parse_args()
    reference = None
    if args.reference is not None:
        try:
            reference = json.loads(args.reference.read_text(encoding="utf-8-sig"))
            if not isinstance(reference, dict):
                raise ValueError("The reference must be a JSON object keyed by topic.")
        except (OSError, ValueError) as error:
            parser.exit(2, f"audit_splits: {args.reference}: {error}\n")

    reports = []
    for topic_dir in args.topics:
        try:
            report = audit_splits(topic_dir, include_membership=args.include_membership)
            if reference is not None:
                topic = topic_dir.resolve().name.upper()
                expected = reference.get(topic)
                if not isinstance(expected, dict):
                    raise ValueError(f"The reference has no counts for topic folder {topic!r}.")
                report["reference_check"] = compare_reference(report, expected)
            reports.append(report)
        except (OSError, ValueError) as error:
            parser.exit(2, f"audit_splits: {topic_dir}: {error}\n")
    print(json.dumps(reports, indent=2))
    if reference is not None and any(not report["reference_check"]["matches"] for report in reports):
        parser.exit(1)


if __name__ == "__main__":
    main()
