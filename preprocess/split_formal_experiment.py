"""Build chronological splits for the four TE-GCN topics. See --help for inputs."""

from __future__ import annotations

import argparse
import bz2
import csv
import json
import tarfile
from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from math import ceil
from pathlib import Path, PurePosixPath


WINDOW = timedelta(hours=6)
SPLITS = ("train", "validation", "test")
# Escaped literals preserve the Chinese labels used by the source Weibo files.
WEIBO_LABELS = {"false", "rumour", "rumor", "unverified", "unverified rumour",
                "unverified rumor", "\u865a\u5047", "\u8c23\u8a00",
                "\u672a\u6838\u5b9e", "\u672a\u6838\u5b9e\u8c23\u8a00"}
WEIBO_FALSE = {"false", "\u865a\u5047"}
PHEME_SAMPLE_LABELS = {"verified_false", "unverified"}
WEIBO_KINDS = {"source", "repost", "comment", "like"}


@dataclass(frozen=True)
class Topic:
    name: str
    event: str | None
    start: str
    end: str


TOPICS = {
    "A": Topic("Han Han's Triple Door ghostwriting", None, "2012-02-05T00:00:00+08:00",
               "2012-05-16T00:00:00+08:00"),
    "B": Topic("Zhang Jie donation controversy", None, "2012-05-02T00:00:00+08:00",
               "2012-07-15T00:00:00+08:00"),
    "C": Topic("Sydney siege", "sydneysiege", "2014-12-15T00:00:00+11:00",
               "2014-12-20T00:00:00+11:00"),
    "D": Topic("Charlie Hebdo attack", "charliehebdo", "2015-01-07T00:00:00+01:00",
               "2015-01-23T00:00:00+01:00"),
}
COUNT_FIELDS = ("cutoffs", "test_cutoffs", "samples", "test_samples")
SAMPLE_FIELDS = ("cascade_id", "cutoff_utc", "target_end_utc",
                 "observed_interactions", "target_propagation")
Interval = tuple[datetime, datetime]


@dataclass(frozen=True)
class Event:
    at: datetime
    user_id: str
    parent_id: str = ""
    parent_user_id: str = ""


@dataclass
class Cascade:
    source: Event
    interactions: dict[str, Event]


@dataclass
class AugThread:
    source: Event | None = None
    replies: dict[str, Event] = field(default_factory=dict)


def to_utc(value: str) -> datetime:
    """Convert a timezone-aware timestamp to UTC."""
    try:
        at = datetime.fromisoformat(value)
    except ValueError:
        at = parsedate_to_datetime(value)
    if at.tzinfo is None:
        raise ValueError(f"Timestamp lacks a timezone: {value}")
    return at.astimezone(timezone.utc)


def read_coverage(path: Path | None) -> dict[str, list[Interval]]:
    """Load verified collection intervals and merge adjoining intervals while preserving gaps."""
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
                start = to_utc((row["start"] or "").strip())
                end = to_utc((row["end"] or "").strip())
                if topic not in TOPICS or start >= end:
                    raise ValueError("Invalid topic or collection interval.")
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path} row {reader.line_num}: {exc}") from exc
            coverage.setdefault(topic, []).append((start, end))
    for topic, intervals in coverage.items():
        merged = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        coverage[topic] = merged
    return coverage


def observed_bounds(cascades: dict[str, Cascade], start: datetime, end: datetime) -> list[Interval]:
    """Estimate observed bounds from retained posts and interactions. Coverage remains unverified."""
    first, last = end, start
    for cascade in cascades.values():
        if not start <= cascade.source.at <= end:
            continue
        first = min(first, cascade.source.at)
        last = max(last, cascade.source.at)
        for event in cascade.interactions.values():
            if cascade.source.at <= event.at <= end:
                last = max(last, event.at)
    return [(first, last)] if first < last else []


def identifier(row, key):
    value = row.get(key + "_str") or row.get(key)
    return str(value) if value else ""


def read_pheme_event(row: dict, expected_id: str) -> Event:
    tweet_id = identifier(row, "id")
    user_id = identifier(row.get("user") or {}, "id")
    if tweet_id != expected_id or not user_id:
        raise ValueError(f"Tweet {expected_id} has an invalid tweet ID or user ID.")
    return Event(to_utc(row["created_at"]), user_id,
                 identifier(row, "in_reply_to_status_id"),
                 identifier(row, "in_reply_to_user_id"))


def pheme_veracity(annotation: dict) -> str:
    """Map PHEME annotations to false, true, unverified or invalid."""
    misinformation = str(annotation.get("misinformation"))
    true = str(annotation["true"]) if "true" in annotation else "0"
    return {("1", "0"): "verified_false", ("0", "1"): "verified_true",
            ("0", "0"): "unverified"}.get((misinformation, true), "invalid_veracity")


def read_pheme(root: Path, event: str, audit: Counter) -> tuple[dict, dict]:
    """Load eligible cascades and keep all original source labels for merge checks."""
    rumours = root / f"{event}-all-rnr-threads" / "rumours"
    if not rumours.is_dir():
        raise ValueError(f"PHEME event directory not found: {rumours}")
    cascades = {}
    labels = {}
    for thread in sorted(rumours.iterdir()):
        if not (thread.is_dir() and thread.name.isdigit()):
            continue
        annotation = thread / "annotation.json"
        if not annotation.is_file():
            labels[thread.name] = "missing_veracity"
            audit["missing_veracity_annotation"] += 1
            continue
        label = pheme_veracity(json.loads(annotation.read_bytes()))
        labels[thread.name] = label
        audit[f"pheme_{label}_threads"] += 1
        if label not in PHEME_SAMPLE_LABELS:
            continue
        source = thread / "source-tweets" / f"{thread.name}.json"
        if not source.is_file():
            audit["missing_source_tweet"] += 1
            continue
        source_row = json.loads(source.read_bytes())
        cascade = Cascade(read_pheme_event(source_row, thread.name), {})
        for reply in sorted((thread / "reactions").glob("*.json")):
            if reply.stem.isdigit() and reply.stem != thread.name:
                cascade.interactions[reply.stem] = read_pheme_event(
                    json.loads(reply.read_bytes()), reply.stem)
        cascades[thread.name] = cascade
    non_rumours = rumours.parent / "non-rumours"
    if non_rumours.is_dir():
        labels.update((thread.name, "non_rumour") for thread in non_rumours.iterdir()
                      if thread.name.isdigit() and thread.is_dir())
    return cascades, labels


def read_pheme_aug(path: Path) -> dict:
    """Stream candidate source posts and replies. Use replies as the PHEME interaction edges."""
    by_event = {TOPICS[key].event: key for key in ("C", "D")}
    candidates = {key: {} for key in by_event.values()}
    with bz2.open(path, "rb") as stream, tarfile.open(fileobj=stream, mode="r|") as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if len(parts) != 6 or not member.isfile():
                continue
            _, event, category, cascade_id, kind, filename = parts
            topic = by_event.get(event)
            if topic is None or category != "rumours" or not cascade_id.isdigit():
                continue
            post_id = Path(filename).stem
            if (not filename.endswith(".json") or not post_id.isdigit()
                    or kind not in {"source-tweets", "reactions"}):
                continue
            with archive.extractfile(member) as content:
                row = json.load(content)
            thread = candidates[topic].setdefault(cascade_id, AugThread())
            if kind == "source-tweets" and post_id == cascade_id:
                thread.source = read_pheme_event(row, post_id)
            elif kind == "reactions" and post_id != cascade_id:
                thread.replies[post_id] = read_pheme_event(row, post_id)
    return candidates


def add_replies(cascade: Cascade, replies: dict, audit: Counter) -> None:
    for post_id, reply in replies.items():
        if post_id in cascade.interactions:
            audit["aug_duplicate_reply_ids"] += 1
        else:
            cascade.interactions[post_id] = reply
            audit["aug_new_reply_ids"] += 1


def merge_pheme(cascades: dict, labels: dict, candidates: dict, audit: Counter,
                *, original_sources_only: bool = False) -> tuple[dict, dict]:
    """Merge replies by source post and apply the requested scope to augmented sources."""
    cascades = {cid: cascade for cid, cascade in cascades.items() if labels[cid] in PHEME_SAMPLE_LABELS}
    evidence = {cid: (labels[cid], cid) for cid in cascades}
    audit["aug_rumour_thread_candidates"] = len(candidates)
    for cid, thread in sorted(candidates.items()):
        label = labels.get(cid)
        if label is not None and label not in PHEME_SAMPLE_LABELS:
            audit[f"aug_excluded_{label}"] += 1
            continue
        if cid in cascades:
            audit["aug_same_root_threads"] += 1
        elif original_sources_only:
            audit["aug_excluded_without_original_source"] += 1
            continue
        elif thread.source is None:
            audit["aug_missing_source_tweet"] += 1
            continue
        else:
            cascades[cid] = Cascade(thread.source, {})
            if label is None:
                evidence[cid] = ("aug_unverified_no_veracity", "")
                audit["aug_only_rumour_threads"] += 1
            else:
                evidence[cid] = (label, cid)
                audit["aug_recovered_original_source"] += 1
        add_replies(cascades[cid], thread.replies, audit)
    return cascades, evidence


def read_reviewed_links(path: Path | None) -> dict:
    """Read manually reviewed source links for the selection audit."""
    links = {key: {} for key in TOPICS}
    if path is None:
        return links
    fields = {"topic", "source_id", "false_source_id"}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not fields.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} must contain the topic, source_id and false_source_id columns.")
        for row in reader:
            key, candidate, anchor = ((row[name] or "").strip() for name in
                                      ("topic", "source_id", "false_source_id"))
            if key not in links or not candidate or not anchor or candidate == anchor:
                raise ValueError(f"{path} row {reader.line_num}: invalid source link.")
            if links[key].setdefault(candidate, anchor) != anchor:
                raise ValueError(f"{path} row {reader.line_num}: source link conflicts with an earlier row.")
    return links


def record_reviewed_links(evidence: dict, reviewed: dict, topic: str) -> None:
    """Record reviewed links for provenance while keeping the original labels and eligibility."""
    for candidate, anchor in reviewed.items():
        if candidate not in evidence or evidence.get(anchor, (None, ""))[0] != "verified_false":
            raise ValueError(f"Invalid reviewed link for topic {topic}: {candidate} -> {anchor}. "
                             "Both sources must be eligible, and the linked source must be verified false.")
        evidence[candidate] = (evidence[candidate][0], anchor)


def read_weibo(path: Path, audit: Counter) -> tuple[dict, dict]:
    """Read the Weibo interactions for one topic and the original cascade labels."""
    roots = {}
    interactions = {}
    columns = {"cascade_id", "event_id", "created_at", "user_id", "kind",
               "parent_event_id", "parent_user_id", "veracity"}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not columns.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(columns - set(reader.fieldnames or ())))}")
        for row in reader:
            try:
                cascade_id, event_id, user_id, kind = (
                    (row[name] or "").strip()
                    for name in ("cascade_id", "event_id", "user_id", "kind"))
                if not (cascade_id and event_id and user_id and kind in WEIBO_KINDS):
                    raise ValueError("Invalid cascade ID, event ID, user ID or event kind.")
                record = Event(to_utc((row["created_at"] or "").strip()), user_id,
                               (row["parent_event_id"] or "").strip(),
                               (row["parent_user_id"] or "").strip())
                if kind == "source":
                    if event_id != cascade_id:
                        raise ValueError("For a source post, event_id must match cascade_id.")
                    item = (record, (row["veracity"] or "").strip().lower())
                    if roots.setdefault(cascade_id, item) != item:
                        raise ValueError(f"Conflicting duplicate records for source post {cascade_id}.")
                else:
                    if event_id == cascade_id:
                        raise ValueError("An interaction event_id must differ from the source post ID.")
                    events = interactions.setdefault(cascade_id, {})
                    if events.setdefault(event_id, record) != record:
                        raise ValueError(f"Conflicting duplicate records for interaction {event_id}.")
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path} row {reader.line_num}: {exc}") from exc
    audit["interactions_without_source"] = sum(len(rows) for cid, rows in interactions.items() if cid not in roots)
    evidence = {}
    for cid, (_, label) in roots.items():
        if label in WEIBO_LABELS:
            reason = "verified_false" if label in WEIBO_FALSE else "source_rumour_label"
            evidence[cid] = (reason, cid)
    audit["unselected_source_threads"] = len(roots) - len(evidence)
    return ({cid: Cascade(roots[cid][0], interactions.get(cid, {})) for cid in evidence}, evidence)


def interaction_times(cascade_id: str, cascade: Cascade, start: datetime,
                      end: datetime, audit: Counter) -> list[datetime]:
    """Count each interaction with an identifiable parent user, including repeated user pairs."""
    times = []
    for record in cascade.interactions.values():
        if not max(start, cascade.source.at) <= record.at < end:
            continue
        parent = (cascade.source if record.parent_id == cascade_id
                  else cascade.interactions.get(record.parent_id))
        if parent is not None and parent.at > record.at:
            audit["child_before_parent"] += 1
            continue
        parent_user_id = parent.user_id if parent is not None else record.parent_user_id
        if not parent_user_id or parent_user_id == record.user_id:
            audit["unresolved_parent_or_self_loop"] += 1
            continue
        times.append(record.at)
    return sorted(times)


def target_cutoffs(start: datetime, end: datetime, coverage: list[Interval]) -> tuple[list, list]:
    """Keep calendar cutoffs whose entire six-hour target window lies within one interval."""
    cutoffs = []
    rejected = []
    cutoff = start + WINDOW
    while cutoff + WINDOW <= end:
        if any(left <= cutoff and cutoff + WINDOW <= right for left, right in coverage):
            cutoffs.append(cutoff)
        else:
            rejected.append(cutoff)
        cutoff += WINDOW
    return cutoffs, rejected


def build_samples(cascades: dict[str, Cascade], start: datetime, end: datetime,
                  cutoffs: list[datetime], audit: Counter):
    """Sample cascades with prior qualifying interactions at cutoffs that pass the coverage check."""

    # Interactions at the cutoff count toward the target. The history ends just before it.
    by_cutoff = {}
    for cascade_id, cascade in sorted(cascades.items()):
        if not start <= cascade.source.at < end:
            continue
        audit["sources_in_period"] += 1
        times = interaction_times(cascade_id, cascade, start, end, audit)
        if not cutoffs or not times or times[0] >= cutoffs[-1]:
            audit["sources_without_eligible_history"] += 1
            continue
        audit["sources_with_eligible_history"] += 1
        for cutoff in cutoffs:
            if cutoff <= cascade.source.at:
                continue
            observed = bisect_left(times, cutoff)
            if observed == 0:
                continue
            target_end = cutoff + WINDOW
            target = bisect_left(times, target_end) - observed
            by_cutoff.setdefault(cutoff, []).append((
                cascade_id, cutoff.isoformat(), target_end.isoformat(), observed, target))
    return sorted(by_cutoff.items())


def split_groups(groups: list) -> dict:
    """Split at the 70% and 90% cutoff boundaries while keeping all three splits nonempty."""
    n = len(groups)
    if n < 3:
        raise ValueError(f"Only {n} valid cutoffs are available. Three splits require at least three.")
    train_end = min(7 * n // 10, n - 2)
    validation_end = 9 * n // 10
    return dict(zip(SPLITS, (groups[:train_end], groups[train_end:validation_end],
                             groups[validation_end:])))


def write_topic(directory: Path, splits: dict) -> dict:
    """Write model inputs and per-split audit tables from the same cutoff groups."""
    directory.mkdir()
    details = {}
    with (
        (directory / "samples.csv").open("x", encoding="utf-8", newline="") as sample_stream,
        (directory / "splits.csv").open("x", encoding="utf-8", newline="") as split_stream,
    ):
        sample_writer = csv.writer(sample_stream)
        sample_writer.writerow(("cascade_id", "cutoff", "target"))
        split_writer = csv.writer(split_stream)
        split_writer.writerow(("cutoff", "split", "sample_count"))
        for split, groups in splits.items():
            with (directory / f"{split}.csv").open("x", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(SAMPLE_FIELDS)
                for cutoff, samples in groups:
                    writer.writerows(samples)
                    # Use the first integer timestamp in the target window.
                    cutoff_seconds = ceil(cutoff.timestamp())
                    split_writer.writerow((cutoff_seconds, split, len(samples)))
                    sample_writer.writerows((cascade_id, cutoff_seconds, target)
                                            for cascade_id, _, _, _, target in samples)
            details[split] = {"cutoffs": len(groups), "samples": sum(len(rows) for _, rows in groups),
                              "first_cutoff_utc": groups[0][0].isoformat(),
                              "last_cutoff_utc": groups[-1][0].isoformat()}
    return details


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build six-hour train, validation and test manifests for the four TE-GCN topics.",
        epilog=("Weibo CSV columns: cascade_id, event_id, created_at, user_id, kind, "
                "parent_event_id, parent_user_id, veracity. For a source post, set kind to source "
                "and use the dataset's veracity label. The unverified label denotes a rumour "
                "with unresolved veracity. For reposts, comments and likes, use repost, comment "
                "or like and provide a parent event ID or parent user ID. "
                "Timestamps must include a timezone, for example 2012-02-05T10:00:00+08:00."))
    parser.add_argument("--pheme", type=Path, required=True,
                        help="Directory containing the extracted original PHEME data.")
    parser.add_argument("--pheme-aug", type=Path, help="Optional filtered PHEME-Aug v2.0 archive.")
    parser.add_argument("--pheme-original-sources-only", action="store_true",
                        help=("Sample only original PHEME sources marked false or unverified. "
                              "PHEME-Aug supplements replies to those posts."))
    parser.add_argument("--a", type=Path, help="CSV of Weibo source posts and interactions for topic A.")
    parser.add_argument("--b", type=Path, help="CSV of Weibo source posts and interactions for topic B.")
    parser.add_argument("--reviewed-links", type=Path,
                        help="Reviewed links CSV for the audit, with columns topic, source_id and false_source_id.")
    parser.add_argument("--period", nargs=3, action="append", default=[],
                        metavar=("TOPIC", "START", "END"),
                        help="Observation period and six-hour cutoff anchor. Repeat for other topics.")
    parser.add_argument("--coverage", type=Path,
                        help=("Verified collection intervals CSV with columns topic, start and end. "
                              "Use timezone-aware timestamps. A topic can have multiple intervals."))
    parser.add_argument("--allow-observed-coverage", action="store_true",
                        help=("Use observed timestamps for an exploratory split and mark coverage as unverified."))
    parser.add_argument("--out", type=Path, required=True, help="New output directory.")
    args = parser.parse_args()

    try:
        periods = {key: (to_utc(topic.start), to_utc(topic.end)) for key, topic in TOPICS.items()}
        for key, start, end in args.period:
            if key not in TOPICS or to_utc(start) >= to_utc(end):
                raise ValueError(f"Invalid observation period: {key} {start} {end}")
            periods[key] = (to_utc(start), to_utc(end))
        if args.out.exists():
            raise ValueError(f"Choose a new output directory. This directory already exists: {args.out}")
        audits = {key: Counter() for key in TOPICS}
        confirmed_coverage = read_coverage(args.coverage)
        reviewed = read_reviewed_links(args.reviewed_links)
        for key, supplied in (("A", args.a), ("B", args.b)):
            if reviewed[key] and supplied is None:
                raise ValueError(f"Topic {key} has reviewed links but no candidate data.")
        candidates = read_pheme_aug(args.pheme_aug) if args.pheme_aug else {"C": {}, "D": {}}
        data, evidence = {}, {}
        for key in ("C", "D"):
            original, labels = read_pheme(args.pheme, TOPICS[key].event, audits[key])
            data[key], evidence[key] = merge_pheme(
                original, labels, candidates[key], audits[key],
                original_sources_only=args.pheme_original_sources_only,
            )
        for key, path in (("A", args.a), ("B", args.b)):
            if path:
                data[key], evidence[key] = read_weibo(path, audits[key])
        for key in data:
            record_reviewed_links(evidence[key], reviewed[key], key)

        prepared = {}
        pheme_labels = ["verified_false", "unverified"]
        if not args.pheme_original_sources_only:
            pheme_labels.append("aug_unverified_no_veracity")
        report = {"cutoff_hours": 6, "split_ratio": [7, 2, 1],
                  "requires_pre_cutoff_interaction": True,
                  "coverage_source": str(args.coverage.resolve()) if args.coverage else None,
                  "allow_observed_coverage": args.allow_observed_coverage,
                  "pheme_eligible_labels": pheme_labels,
                  "pheme_original_sources_only": args.pheme_original_sources_only,
                  "pheme_source": str(args.pheme.resolve()),
                  "pheme_aug_source": str(args.pheme_aug.resolve()) if args.pheme_aug else None,
                  "reviewed_links_source": str(args.reviewed_links.resolve()) if args.reviewed_links else None,
                  "topics": {}}
        for key, topic in TOPICS.items():
            start, end = periods[key]
            summary = {"name": topic.name, "start_utc": start.isoformat(), "end_utc": end.isoformat()}
            report["topics"][key] = summary
            if key not in data:
                summary.update(status="missing_weibo_input", actual=None)
                continue
            summary["retained_source_count"] = len(data[key])
            summary["selection_counts"] = dict(Counter(reason for reason, _ in evidence[key].values()))
            coverage = confirmed_coverage.get(key, [])
            if coverage:
                mode = "verified_intervals"
            elif args.allow_observed_coverage:
                mode = "observed_bounds_unverified"
                coverage = observed_bounds(data[key], start, end)
            else:
                mode = "missing_verified_coverage"
            cutoffs, rejected = target_cutoffs(start, end, coverage)
            summary["target_coverage"] = {
                "mode": mode,
                "intervals_utc": [[left.isoformat(), right.isoformat()] for left, right in coverage],
                "calendar_cutoffs": len(cutoffs) + len(rejected),
                "cutoffs_passing_check": len(cutoffs),
                "excluded_cutoffs_utc": [cutoff.isoformat() for cutoff in rejected],
            }
            if mode == "missing_verified_coverage":
                summary.update(status=mode, actual=None, input_audit=dict(audits[key]))
                continue
            groups = build_samples(data[key], start, end, cutoffs, audits[key])
            summary["input_audit"] = dict(audits[key])
            sampled_sources = {row[0] for _, rows in groups for row in rows}
            summary["sampled_source_counts"] = dict(
                Counter(evidence[key][cid][0] for cid in sorted(sampled_sources)))
            if len(groups) < 3:
                summary.update(status="too_few_cutoffs", actual={"cutoffs": len(groups),
                               "samples": sum(len(rows) for _, rows in groups)})
                continue
            splits = split_groups(groups)
            prepared[key] = splits
            actual = (len(groups), len(splits["test"]), sum(len(rows) for _, rows in groups),
                      sum(len(rows) for _, rows in splits["test"]))
            status = "split_written" if mode == "verified_intervals" else "exploratory_split_written"
            summary.update(status=status, actual=dict(zip(COUNT_FIELDS, actual)))

        args.out.mkdir(parents=True)
        for key, splits in prepared.items():
            report["topics"][key]["splits"] = write_topic(args.out / key, splits)
        with (args.out / "selection.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("topic", "source_id", "selection_reason", "anchor_source_ids"))
            for key, rows in sorted(evidence.items()):
                writer.writerows((key, cid, *reason) for cid, reason in sorted(rows.items()))
        (args.out / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
        for key, summary in report["topics"].items():
            message = {"missing_weibo_input": "Missing Weibo input", "too_few_cutoffs": "Too few valid cutoffs",
                       "missing_verified_coverage": "Missing verified collection intervals",
                       "exploratory_split_written": "Exploratory split from observed bounds (coverage unverified)",
                       "split_written": "Split written"}[summary["status"]]
            print(f"{key} {message} {summary['actual'] or ''}")
        print(args.out.resolve())
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
        parser.exit(1, f"Split generation failed: {exc}\n")


if __name__ == "__main__":
    main()
