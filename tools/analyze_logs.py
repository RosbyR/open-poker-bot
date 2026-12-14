"""Summarise hand logs: results, decision latency, fallbacks/timeouts (acceptance criteria 2 and 5).

  python -m tools.analyze_logs              # all files in logs/
  python -m tools.analyze_logs logs/hands-20261211.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def load(paths):
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    paths = argv or sorted(Path("logs").glob("hands-*.jsonl"))
    hands = list(load(paths))
    if not hands:
        print("no hands logged yet")
        return
    net = sum(h.get("net") or 0 for h in hands)
    decisions = [d for h in hands for d in h.get("decisions", [])]
    lat = sorted(d.get("latency_ms", 0) for d in decisions)
    src = Counter(d.get("source") for d in decisions)
    acts = Counter(d.get("action") for d in decisions)
    vpip = sum(1 for h in hands if any(d.get("street") == "preflop" and d.get("action") in ("call", "raise", "all_in")
                                        for d in h.get("decisions", [])))
    print(f"hands: {len(hands)}   net: {net:+} chips   ({100 * net / 20 / len(hands):+.1f} bb/100)")
    print(f"decisions: {len(decisions)}   sources: {dict(src)}   actions: {dict(acts)}")
    print(f"VPIP: {100 * vpip / len(hands):.1f}%")
    if lat:
        q = lambda f: lat[min(len(lat) - 1, int(f * len(lat)))]
        print(f"latency ms: p50 {q(0.5):.0f}   p95 {q(0.95):.0f}   max {lat[-1]:.0f}")
    bad = src.get("timeout", 0) + src.get("error", 0)
    print("OK: no timeouts or strategy errors" if bad == 0 else f"WARNING: {bad} fallbacks (timeout/error)")


if __name__ == "__main__":
    main()
