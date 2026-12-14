"""Saves learner state and opponent stats to one JSON file. Writes are atomic (tmp + replace)."""

from __future__ import annotations

import json
import os
from pathlib import Path


def load_state(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        return {"version": 1, "contexts": {}, "opponents": {}}
    with open(p, "r", encoding="utf-8") as f:
        d = json.load(f)
    d.setdefault("contexts", {})
    d.setdefault("opponents", {})
    return d


def save_state(path: str | Path, state: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=1, sort_keys=True)
    os.replace(tmp, p)
