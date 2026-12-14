"""Every finished hand is logged twice:
  logs/hands-YYYYMMDD.jsonl  one JSON line: events, our decisions (latency, votes), result, learning
  logs/hands-YYYYMMDD.md     the same hand as a readable hand history (handlog/readable.py)
Dates are UTC. A failure to render the readable copy never loses the JSON line."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from .readable import render

log = logging.getLogger(__name__)


class HandLogger:
    def __init__(self, log_dir: str | Path):
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.hands = 0  # dealt hands this session
        self.net = 0

    def write(self, record: dict) -> None:
        record = dict(record)
        record.setdefault("ts", time.time())
        name = time.strftime("hands-%Y%m%d.jsonl", time.gmtime(record["ts"]))
        with open(self.dir / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
        if record.get("dealt"):
            self.hands += 1
            self.net += record.get("net") or 0
        try:
            text = render(record, (self.hands, self.net) if record.get("dealt") else None)
            with open(self.dir / name.replace(".jsonl", ".md"), "a", encoding="utf-8") as f:
                f.write(text + "\n")
        except Exception:
            log.exception("could not render the readable hand history")
