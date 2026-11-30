"""Select verified true posts linked to false claims for the topic C and D graphs."""

from __future__ import annotations

import argparse
import bz2
import csv
import json
import re
import tarfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath

if __package__:
    from .split_formal_experiment import TOPICS, identifier, pheme_veracity, to_utc
else:
    from split_formal_experiment import TOPICS, identifier, pheme_veracity, to_utc


STATUS_URL = re.compile(r"https?://(?:www\.|mobile\.)?(?:twitter\.com|x\.com)/[^/]+/status/(\d+)(?:\b|$)")
FALSE, TRUE = "verified_false", "verified_true"


@dataclass(frozen=True)
class Post:
    at: datetime
    parent_id: str
    references: tuple[tuple[str, str], ...]


@dataclass
class Thread:
    label: str
    posts: dict[str, Post] = field(default_factory=dict)


def parse_post(row: dict, expected_id: str) -> Post:
    """Keep the timestamp, reply relationship and referenced post IDs."""
    if identifier(row, "id") != expected_id:
        raise ValueError(f"Post ID does not match the filename: {expected_id}")
    parent = identifier(row, "in_reply_to_status_id")
    quote = identifier(row, "quoted_status_id") or identifier(row.get("quoted_status") or {}, "id")
    retweet = identifier(row.get("retweeted_status") or {}, "id")
    references = [(kind, target) for kind, target in (("reply", parent), ("quote", quote),
                                                       ("retweet", retweet)) if target]
    for link in (row.get("entities") or {}).get("urls", ()):
        match = STATUS_URL.match(link.get("expanded_url") or "")
        if match:
            references.append(("post_url", match[1]))
    return Post(to_utc(row["created_at"]), parent, tuple(dict.fromkeys(references)))


def load_original(root: Path, topic: str, start: datetime, end: datetime) -> dict[str, Thread]:
    """Identify true and false source posts from original PHEME veracity annotations."""
    event = TOPICS[topic].event
    path = root / f"{event}-all-rnr-threads" / "rumours"
    if not path.is_dir():
        raise ValueError(f"Original PHEME topic directory not found: {path}")
    threads = {}
    for folder in sorted(path.iterdir()):
        cid = folder.name
        annotation = folder / "annotation.json"
        source_path = folder / "source-tweets" / f"{cid}.json"
        if not cid.isdigit() or not annotation.is_file() or not source_path.is_file():
            continue
        label = pheme_veracity(json.loads(annotation.read_bytes()))
        if label not in {FALSE, TRUE}:
            continue
        source = parse_post(json.loads(source_path.read_bytes()), cid)
        if not start <= source.at < end:
            continue
        thread = Thread(label, {cid: source})
        for reaction in (folder / "reactions").glob("*.json"):
            if reaction.stem.isdigit() and reaction.stem != cid:
                post = parse_post(json.loads(reaction.read_bytes()), reaction.stem)
                if source.at <= post.at < end:
                    thread.posts[reaction.stem] = post
        threads[cid] = thread
    return threads


def supplement_replies(path: Path, topics: dict, periods: dict, audits: dict) -> None:
    """Add augmented replies by source post ID, giving original records and labels priority."""
    event_topics = {TOPICS[topic].event: topic for topic in topics}
    with bz2.open(path, "rb") as stream, tarfile.open(fileobj=stream, mode="r|") as archive:
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if len(parts) != 6 or not member.isfile():
                continue
            _, event, category, cid, kind, filename = parts
            topic = event_topics.get(event)
            if topic is None or category not in {"rumours", "non-rumours"} or kind != "reactions":
                continue
            thread = topics[topic].get(cid)
            post_id = Path(filename).stem
            if thread is None or not filename.endswith(".json") or not post_id.isdigit():
                continue
            if post_id in thread.posts:
                audits[topic]["augmentation_duplicate_replies"] += 1
                continue
            with archive.extractfile(member) as content:
                post = parse_post(json.load(content), post_id)
            if thread.posts[cid].at <= post.at < periods[topic][1]:
                thread.posts[post_id] = post
                audits[topic]["augmentation_new_replies"] += 1


def find_links(threads: dict[str, Thread]) -> dict:
    """Pair true and false source posts through direct links and retain the earliest visible evidence."""
    owners = defaultdict(list)
    for cid, thread in threads.items():
        for post_id, post in thread.posts.items():
            owners[post_id].append((cid, post.at))
    links = {}
    for cid, thread in threads.items():
        for post_id, post in thread.posts.items():
            # A labelled source post in another thread's replies links the two by post ID.
            references = (*post.references, ("source_in_thread", post_id)) if post_id in threads else post.references
            for kind, target in references:
                for other_id, target_at in owners.get(target, ()):
                    if threads[other_id].label == thread.label or target_at > post.at:
                        continue
                    false_id, true_id = (cid, other_id) if thread.label == FALSE else (other_id, cid)
                    evidence = (post.at, kind, post_id, target)
                    pair = (false_id, true_id)
                    if pair not in links or evidence < links[pair]:
                        links[pair] = evidence
    return links


def add_reviewed_pairs(path: Path, topics: dict, links: dict, periods: dict) -> None:
    """Read reviewed links about the same claim or its debunking, with evidence timestamps."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"topic", "false_source_id", "true_source_id", "observed_at", "reason"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"The reviewed pairs file must contain these columns: {', '.join(sorted(required))}")
        for row in reader:
            topic, false_id, true_id, time, reason = ((row[k] or "").strip() for k in
                                                       ("topic", "false_source_id", "true_source_id", "observed_at", "reason"))
            false_thread = topics.get(topic, {}).get(false_id)
            true_thread = topics.get(topic, {}).get(true_id)
            if not (false_thread and false_thread.label == FALSE
                    and true_thread and true_thread.label == TRUE and reason):
                raise ValueError(f"Row {reader.line_num}: use the topic's labelled true and false source posts "
                                 "and provide a reason for the link.")
            at = to_utc(time)
            if not max(false_thread.posts[false_id].at, true_thread.posts[true_id].at) <= at < periods[topic][1]:
                raise ValueError(f"Row {reader.line_num}: the evidence time must follow both posts and fall "
                                 "within the study observation period.")
            pair = (false_id, true_id)
            evidence = (at, f"reviewed: {reason}", "", "")
            if pair not in links[topic] or evidence < links[topic][pair]:
                links[topic][pair] = evidence


def write_outputs(out: Path, topics: dict, pairs: dict, periods: dict, audits: dict) -> dict:
    """Export link evidence and true-post context, deduplicated by post ID with earliest availability."""
    report = {}
    out.mkdir(parents=True)
    with (out / "associations.csv").open("w", encoding="utf-8", newline="") as pair_stream, \
         (out / "linked_true_posts.csv").open("w", encoding="utf-8", newline="") as post_stream:
        pair_writer, post_writer = csv.writer(pair_stream), csv.writer(post_stream)
        pair_writer.writerow(("topic", "false_source_id", "true_source_id", "association_at_utc",
                              "evidence", "evidence_post_id", "referenced_post_id"))
        post_writer.writerow(("topic", "post_id", "reply_to_post_id", "posted_at_utc", "available_at_utc"))
        for topic, threads in topics.items():
            available_sources = {}
            for (false_id, true_id), (at, method, post_id, target) in sorted(pairs[topic].items()):
                pair_writer.writerow((topic, false_id, true_id, at.isoformat(), method, post_id, target))
                available_sources[true_id] = min(at, available_sources.get(true_id, at))
            unique_posts = {}
            for cid, evidence_time in available_sources.items():
                for post_id, post in threads[cid].posts.items():
                    row = (max(post.at, evidence_time), post.at, post.parent_id)
                    if post_id not in unique_posts or row < unique_posts[post_id]:
                        unique_posts[post_id] = row
            for post_id, (available, posted, parent_id) in sorted(unique_posts.items()):
                post_writer.writerow((topic, post_id, parent_id, posted.isoformat(), available.isoformat()))
            start, end = periods[topic]
            report[topic] = {"start_utc": start.isoformat(), "end_utc": end.isoformat(),
                             "source_counts": dict(Counter(t.label for t in threads.values())),
                             "linked_true_sources": len(available_sources),
                             "true_false_pairs": len(pairs[topic]), "unique_true_context_posts": len(unique_posts),
                             "evidence_counts": dict(Counter(item[1] for item in pairs[topic].values())),
                             **audits[topic]}
    (out / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheme", type=Path, required=True,
                        help="Directory containing the extracted original PHEME data.")
    parser.add_argument("--pheme-aug", type=Path, required=True, help="Filtered PHEME-Aug v2.0 archive.")
    parser.add_argument("--reviewed-pairs", type=Path, help="Optional CSV of reviewed true and false source pairs.")
    parser.add_argument("--out", type=Path, required=True, help="New output directory.")
    args = parser.parse_args()
    try:
        if args.out.exists():
            raise ValueError(f"Output directory already exists: {args.out}")
        periods = {topic: (to_utc(TOPICS[topic].start), to_utc(TOPICS[topic].end)) for topic in ("C", "D")}
        topics = {topic: load_original(args.pheme, topic, *period) for topic, period in periods.items()}
        audits = {topic: Counter() for topic in topics}
        supplement_replies(args.pheme_aug, topics, periods, audits)
        links = {topic: find_links(threads) for topic, threads in topics.items()}
        if args.reviewed_pairs:
            add_reviewed_pairs(args.reviewed_pairs, topics, links, periods)
        report = write_outputs(args.out, topics, links, periods, audits)
        for topic, item in report.items():
            print(f"{topic}: linked true sources {item['linked_true_sources']}, "
                  f"true-false pairs {item['true_false_pairs']}, "
                  f"unique context posts {item['unique_true_context_posts']}")
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
        parser.exit(1, f"Context selection failed: {exc}\n")


if __name__ == "__main__":
    main()
