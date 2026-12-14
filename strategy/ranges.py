"""Loads the user's preflop chart (ranges.toml).

Run `python -m strategy.ranges ranges.toml` to print what each range covers.
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

from engine.preflop import parse_range, range_percent

SECTIONS = ("open", "call_raise", "three_bet", "call_3bet", "four_bet", "call_allin")
POSITIONS = ("UTG", "HJ", "CO", "BTN", "SB", "BB")


class RangeChart:
    def __init__(self, table: dict[str, dict[str, frozenset]]):
        self.table = table

    @classmethod
    def load(cls, path: str | Path) -> "RangeChart":
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        table: dict[str, dict[str, frozenset]] = {}
        for sec in SECTIONS:
            entries = raw.get(sec, {}) or {}
            table[sec] = {}
            for key, text in entries.items():
                try:
                    table[sec][key] = parse_range(str(text))
                except ValueError as e:
                    raise ValueError(f"{path}: [{sec}] {key}: {e}") from None
        return cls(table)

    def get(self, section: str, position: str) -> frozenset:
        sec = self.table.get(section, {})
        if position in sec:
            return sec[position]
        return sec.get("default", frozenset())

    def contains(self, section: str, position: str, cls: str) -> bool:
        return cls in self.get(section, position)


def _main(path: str) -> None:
    chart = RangeChart.load(path)
    for sec in SECTIONS:
        print(f"[{sec}]")
        for key, rng in chart.table[sec].items():
            print(f"  {key:8s} {100 * range_percent(rng):5.1f}%  ({len(rng)} classes)")


if __name__ == "__main__":
    _main(sys.argv[1] if len(sys.argv) > 1 else "ranges.toml")
