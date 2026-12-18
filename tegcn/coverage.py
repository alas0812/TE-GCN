"""Collection intervals shared by sampling and training."""

import csv
from collections.abc import Iterable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path


TOPIC_IDS = ("A", "B", "C", "D")
Interval = tuple[datetime, datetime]


def to_utc(value: str) -> datetime:
    try:
        at = datetime.fromisoformat(value)
    except ValueError:
        at = parsedate_to_datetime(value)
    if at.tzinfo is None:
        raise ValueError(f"Timestamp lacks a timezone: {value}")
    return at.astimezone(timezone.utc)


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def read_coverage(path: Path | None) -> dict[str, dict[str, list[Interval]]]:
    """Read and merge collection intervals by topic and optional cascade."""
    if path is None:
        return {}
    coverage = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"topic", "start", "end"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} must contain the topic, start and end columns.")
        for row in reader:
            try:
                topic = (row["topic"] or "").strip()
                cascade_id = (row.get("cascade_id") or "").strip()
                start = to_utc((row["start"] or "").strip())
                end = to_utc((row["end"] or "").strip())
                if topic not in TOPIC_IDS or start >= end:
                    raise ValueError("Invalid topic or collection interval.")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path} row {reader.line_num}: {exc}") from exc
            coverage.setdefault(topic, {}).setdefault(cascade_id, []).append((start, end))
    return {topic: {cid: merge_intervals(intervals) for cid, intervals in records.items()}
            for topic, records in coverage.items()}


def covers_window(coverage: Iterable[Interval], start: datetime, end: datetime) -> bool:
    return any(left <= start and end <= right for left, right in coverage)
