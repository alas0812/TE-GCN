"""Frozen text classification and cutoff-level community valence."""

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .data import Event


def score_texts(events: list[Event], checkpoint: Path, language: str, device: str,
                positive_index: int | None, negative_index: int | None) -> dict[str, float]:
    """Score text with a saved, language-specific sentiment classifier."""
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

    if not checkpoint.is_dir():
        raise ValueError("Provide a local directory containing a fine-tuned BERT checkpoint and tokenizer.")
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    expected_labels = 2 if language == "zh" else 3
    if config.model_type != "bert" or config.num_labels != expected_labels:
        raise ValueError(f"Expected a BERT sentiment model with {expected_labels} labels for {language}.")
    labels = {str(label).casefold(): int(index) for index, label in config.id2label.items()}
    pos = positive_index if positive_index is not None else labels.get("positive")
    neg = negative_index if negative_index is not None else labels.get("negative")
    if pos not in range(expected_labels) or neg not in range(expected_labels) or pos == neg:
        raise ValueError("Pass --positive-index and --negative-index for checkpoints without named labels.")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    model, loading = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, config=config, local_files_only=True, trust_remote_code=False, output_loading_info=True,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError("The checkpoint must supply the complete fine-tuned model, including classifier weights.")
    model = model.to(device).eval().requires_grad_(False)
    scores = {}
    with torch.inference_mode():
        for offset in range(0, len(events), 32):
            batch = events[offset:offset + 32]
            tokens = tokenizer([event.text for event in batch], truncation=True, max_length=128,
                               padding=True, return_tensors="pt").to(device)
            p = model(**tokens).logits.softmax(dim=-1)
            scores.update((event.event_id, float(value)) for event, value in zip(batch, (p[:, pos] - p[:, neg]).cpu()))
    return scores


class CommunityValence:
    """Carry forward community valence when a window has no text, as described in Section 4.2."""

    def __init__(self):
        self.previous_labels: dict[str, int] = {}
        self.previous_values: dict[int, float] = {}

    def update(self, labels: dict[str, int], texts: list[Event], scores: dict[str, float]) -> np.ndarray:
        totals: dict[int, list[float]] = defaultdict(list)
        for event in texts:
            if event.text:
                totals[labels[event.actor]].append(scores[event.event_id])
        current = {label: float(np.mean(values)) for label, values in totals.items()}

        # Louvain labels are local to a cutoff. Match memberships before carrying a value forward.
        current_sizes, previous_sizes = Counter(labels.values()), Counter(self.previous_labels.values())
        overlaps = Counter((label, self.previous_labels[node])
                           for node, label in labels.items() if node in self.previous_labels)
        matches = sorted(
            (-count / (current_sizes[a] + previous_sizes[b] - count), -count, a, b)
            for (a, b), count in overlaps.items()
        )
        matched_current, matched_previous = set(), set()
        for _, _, a, b in matches:
            if a in matched_current or b in matched_previous:
                continue
            matched_current.add(a)
            matched_previous.add(b)
            if a not in current and b in self.previous_values:
                current[a] = self.previous_values[b]

        self.previous_labels = labels
        self.previous_values = current
        return np.asarray([current.get(label, 0.0) for label in range(len(current_sizes))], dtype=np.float32)


def polarisation_at_edges(means: np.ndarray, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Compute polarisation weights from mean community valence."""
    return np.abs(means[source] - means[target]) / 2
