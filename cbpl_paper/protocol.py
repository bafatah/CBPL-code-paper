"""One auditable, chronological holdout for every method, including SFT."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .data import DecisionEpisode, parse_rows


@dataclass
class Split:
    train: list[DecisionEpisode]
    test: list[DecisionEpisode]
    excluded: dict[str, str]
    digest: str
    total: int

    def manifest(self):
        return {
            "protocol": "reconstruction / chronological 80:20 with boundary purge",
            "source_sha256": self.digest,
            "source_rows": self.total,
            "train": [r.episode_id for r in self.train],
            "test": [r.episode_id for r in self.test],
            "excluded": self.excluded,
            "exclusion_counts": dict(Counter(self.excluded.values())),
            "duplicate_train_states": len(self.train) - len({e.state_summary for e in self.train}),
            "duplicate_test_states": len(self.test) - len({e.state_summary for e in self.test}),
        }


def partition(rows, rejected=None, digest="synthetic"):
    excluded = dict(rejected or {})
    total = len(rows) + len(excluded)
    if len({e.episode_id for e in rows} | set(excluded)) != total:
        raise ValueError("Each source row needs a unique ID")
    eligible = []
    for e in rows:
        if e.start is None or e.end is None or e.end < e.start:
            excluded[e.episode_id] = "missing or invalid window"
        elif not 2 <= e.current_pumps <= 6:
            excluded[e.episode_id] = "outside configured pump range"
        else:
            eligible.append(e)
    eligible.sort(key=lambda r: (r.start, r.end, r.episode_id))
    if len(eligible) < 2:
        raise ValueError("Need at least two usable, dated episodes")
    cut = eligible[len(eligible) * 4 // 5].start
    test = [e for e in eligible if e.start >= cut]
    seen = {e.state_summary for e in test}
    train = []
    for e in eligible:
        if e.start >= cut:
            continue
        if e.end >= cut:
            excluded[e.episode_id] = "training window overlaps test"
        elif e.state_summary in seen:
            excluded[e.episode_id] = "training state repeated in test"
        else:
            train.append(e)
    if not train:
        raise ValueError("No independent training episodes after overlap checks")
    return Split(train, test, excluded, digest, total)


def from_file(path):
    content = Path(path).read_bytes()
    records = json.loads(content)
    if not isinstance(records, list):
        raise ValueError("Expected a list of input/output pairs")
    return partition(*parse_rows(records), digest=hashlib.sha256(content).hexdigest())
