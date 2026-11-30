"""Load vetted topic records and build chronological split groups."""

import bisect
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import INTERACTION_WEIGHTS, WINDOW_SECONDS

SPLITS = ("train", "validation", "test")
GENDERS = ("unknown", "female", "male")


@dataclass(frozen=True, slots=True)
class Profile:
    gender: str
    followees: int
    followers: int


@dataclass(frozen=True, slots=True)
class Event:
    event_id: str
    cascade_id: str
    timestamp: int
    kind: str
    actor: str
    source: str
    target: str
    text: str


@dataclass(frozen=True, slots=True)
class Sample:
    cascade_id: str
    cutoff: int
    target: int


@dataclass(frozen=True)
class TopicData:
    profiles: dict[str, Profile]
    events: list[Event]
    samples: list[Sample]
    split: dict[int, str]

    @property
    def cutoffs(self) -> list[int]:
        return sorted(self.split)


def read_rows(path: Path, fields: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name} requires columns {', '.join(fields)}.")
        rows = list(reader)
    if any(row.get(field) is None for row in rows for field in fields):
        raise ValueError(f"{path.name} contains an incomplete row.")
    return rows


def identifier(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string.")
    return value.strip()


def load_events(path: Path, profiles: dict[str, Profile]) -> list[Event]:
    events = []
    ids = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                kind = row["kind"]
                actor = identifier(row["actor"], "actor")
                if kind not in INTERACTION_WEIGHTS and kind != "post":
                    raise ValueError(f"Unknown event kind {kind!r}.")
                source = identifier(row["source"], "source") if kind != "post" else actor
                target = identifier(row["target"], "target") if kind != "post" else actor
                event_id = identifier(row["event_id"], "event_id")
                cascade_id = identifier(row["cascade_id"], "cascade_id")
                timestamp = row["timestamp"]
                text = row.get("text", "")
                if type(timestamp) is not int or not isinstance(text, str):
                    raise ValueError("timestamp must be integer Unix seconds and text must be a string.")
                if event_id in ids:
                    raise ValueError(f"Duplicate event ID {event_id!r}.")
                if not {actor, source, target}.issubset(profiles):
                    raise ValueError("Every event user must have a row in profiles.csv.")
                if actor not in (source, target):
                    raise ValueError("The actor must be one of the interaction endpoints.")
                ids.add(event_id)
                events.append(Event(event_id, cascade_id, timestamp, kind, actor, source, target, text.strip()))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path.name} line {line_number}: {error}") from error
    return sorted(events, key=lambda event: (event.timestamp, event.event_id))


def chronological_splits(cutoffs: list[int]) -> dict[int, str]:
    """Group the entire cutoff together and assign it by chronological rank."""
    cutoffs = sorted(set(cutoffs))
    n = len(cutoffs)
    train_end, validation_end = n * 7 // 10, n * 9 // 10
    return dict(zip(cutoffs, ["train"] * train_end + ["validation"] * (validation_end - train_end)
                    + ["test"] * (n - validation_end)))


def load_samples(path: Path) -> list[Sample]:
    samples = [
        Sample(identifier(row["cascade_id"], "cascade_id"), int(row["cutoff"]), int(row["target"]))
        for row in read_rows(path, ("cascade_id", "cutoff", "target"))
    ]
    if any(sample.target < 0 for sample in samples):
        raise ValueError("Propagation counts must be nonnegative.")
    if len({(s.cascade_id, s.cutoff) for s in samples}) != len(samples):
        raise ValueError("Duplicate (cascade_id, cutoff) sample.")
    return sorted(samples, key=lambda s: (s.cutoff, s.cascade_id))


def require_chronological_splits(split: dict[int, str]) -> None:
    if set(split.values()) != set(SPLITS) or list(split[t] for t in sorted(split)) != sorted(
        split.values(), key=SPLITS.index
    ):
        raise ValueError("Training, validation and test groups must be nonempty and in chronological order.")


def write_splits(path: Path, samples: list[Sample], split: dict[int, str]) -> None:
    """Export split membership at cutoff level and the sample count in each group."""
    counts = Counter(sample.cutoff for sample in samples)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("cutoff", "split", "sample_count"))
        writer.writerows((t, split[t], counts[t]) for t in sorted(split))


def load_topic(directory: Path, split_file: Path | None = None) -> TopicData:
    """One topic, with samples and target counts from the original preprocessing."""
    profiles = {}
    for row in read_rows(directory / "profiles.csv", ("user_id", "gender", "followees", "followers")):
        user = identifier(row["user_id"], "user_id")
        sex = row["gender"].strip().lower()
        follows, fans = int(row["followees"]), int(row["followers"])
        if user in profiles or sex not in GENDERS or min(follows, fans) < 0:
            raise ValueError(f"Invalid or repeated profile for user {user!r}.")
        profiles[user] = Profile(sex, follows, fans)
    events = load_events(directory / "events.jsonl", profiles)
    samples = load_samples(directory / "samples.csv")
    cutoffs = sorted({s.cutoff for s in samples})
    if split_file:
        rows = read_rows(split_file, ("cutoff", "split"))
        split = {int(row["cutoff"]): row["split"].strip() for row in rows}
        if len(split) != len(rows) or set(split) != set(cutoffs):
            raise ValueError("The split manifest must assign every cutoff exactly once.")
    else:
        split = chronological_splits(cutoffs)
    require_chronological_splits(split)
    return TopicData(profiles, events, samples, split)


class EventIndex:
    """Index topic and per-cascade observations using half-open time ranges."""

    def __init__(self, events: list[Event]):
        self.events = events
        self.times = [event.timestamp for event in events]
        self.by_cascade = defaultdict(list)
        self.cascade_times = defaultdict(list)
        for event in events:
            self.by_cascade[event.cascade_id].append(event)
            self.cascade_times[event.cascade_id].append(event.timestamp)

    def between(self, start: int, cutoff: int) -> list[Event]:
        return self.events[bisect.bisect_left(self.times, start):bisect.bisect_left(self.times, cutoff)]

    def cascade_before(self, sample: Sample) -> list[Event]:
        events = self.by_cascade[sample.cascade_id]
        return events[:bisect.bisect_left(self.cascade_times[sample.cascade_id], sample.cutoff)]


def observed_users(events: list[Event]) -> tuple[str, ...]:
    return tuple(sorted({user for event in events for user in (event.source, event.target)}))


def sensitivity(events: list[Event], alpha_s: float) -> dict[str, float]:
    """Compute average user sensitivity across the six intervals preceding the cutoff."""
    posts = Counter(event.actor for event in events if event.kind == "post")
    interactions = Counter(event.actor for event in events if event.kind != "post")
    return {user: (posts[user] + alpha_s * interactions[user]) / 6
            for user in posts.keys() | interactions.keys()}


@dataclass(frozen=True)
class Scales:
    profile_min: np.ndarray
    profile_range: np.ndarray
    target_min: int
    target_range: int

    @classmethod
    def fit(cls, data: TopicData, training_users: set[str]) -> "Scales":
        """Fit using only training graph nodes and targets."""
        profiles = np.asarray([(data.profiles[u].followees, data.profiles[u].followers)
                               for u in sorted(training_users)], dtype=np.float64)
        if not len(profiles):
            raise ValueError("The training split contains no observed nodes.")
        targets = [sample.target for sample in data.samples if data.split[sample.cutoff] == "train"]
        span = np.ptp(profiles, axis=0)
        return cls(profiles.min(axis=0), np.where(span == 0, 1, span),
                   min(targets), max(targets) - min(targets) or 1)

    def attributes(self, profile: Profile, response: float) -> np.ndarray:
        counts = (np.array([profile.followees, profile.followers]) - self.profile_min) / self.profile_range
        return np.asarray([*(float(profile.gender == value) for value in GENDERS), *counts, response],
                          dtype=np.float32)

    def target(self, value: int) -> float:
        return (value - self.target_min) / self.target_range


def load_valence(path: Path, text_ids: set[str]) -> dict[str, float]:
    scores = {}
    for row in read_rows(path, ("event_id", "valence")):
        key = identifier(row["event_id"], "event_id")
        valence = float(row["valence"])
        if key in scores or not math.isfinite(valence) or not -1 <= valence <= 1:
            raise ValueError(f"Invalid or repeated valence for event {key!r}.")
        scores[key] = valence
    missing = text_ids - scores.keys()
    if missing:
        raise ValueError(f"Missing valence for {len(missing)} observed text events. Example: {min(missing)}")
    return scores
