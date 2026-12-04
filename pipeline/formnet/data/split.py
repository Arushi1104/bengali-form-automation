from __future__ import annotations

import json
import random
from pathlib import Path

SPLITS = ("train", "val", "test")


def assign_splits(ids: list[str], ratios: dict[str, float], seed: int,
                  existing: dict[str, str] | None = None, new_data_to: str | None = None) -> dict[str, str]:
    existing = {k: v for k, v in (existing or {}).items() if k in set(ids)}
    total_ratio = sum(ratios.get(s, 0) for s in SPLITS)
    if total_ratio <= 0:
        raise ValueError("split ratios must sum to > 0")
    target = {s: ratios.get(s, 0) / total_ratio for s in SPLITS}

    new_ids = sorted(i for i in ids if i not in existing)
    random.Random(seed).shuffle(new_ids)
    out = dict(existing)
    if new_data_to:
        for i in new_ids:
            out[i] = new_data_to
        return out
    counts = {s: sum(1 for v in out.values() if v == s) for s in SPLITS}
    for i in new_ids:
        n = sum(counts.values()) + 1
        s = max(SPLITS, key=lambda s: (target[s] * n - counts[s], target[s]))
        out[i] = s
        counts[s] += 1
    return out


def load_split_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("assignments", {})


def save_split_file(path: Path, assignments: dict[str, str], seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {s: sorted(k for k, v in assignments.items() if v == s) for s in SPLITS}
    path.write_text(json.dumps({"seed": seed, "assignments": assignments, "by_split": summary},
                               ensure_ascii=False, indent=2), encoding="utf-8")
