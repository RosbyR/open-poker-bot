"""Render JSONL hand logs as readable hand histories (Markdown).

  python -m tools.hand_history                         # every logs/*hands-*.jsonl -> stdout
  python -m tools.hand_history logs/old-range-hands-20261211.jsonl > range.md
  python -m tools.hand_history --dealt-only ...         # skip hands we only watched
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from handlog.readable import render


def main(argv=None):
    argv = list(argv if argv is not None else sys.argv[1:])
    dealt_only = "--dealt-only" in argv
    paths = [a for a in argv if a != "--dealt-only"] or sorted(Path("logs").glob("*hands-*.jsonl"))
    sys.stdout.reconfigure(encoding="utf-8")
    hands, net = 0, 0
    for p in paths:
        print(f"## {Path(p).name}\n")
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("dealt"):
                hands += 1
                net += rec.get("net") or 0
            elif dealt_only:
                continue
            print(render(rec, (hands, net) if rec.get("dealt") else None))


if __name__ == "__main__":
    main()
