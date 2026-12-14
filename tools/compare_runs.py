"""Compare live runs: chips (with a confidence interval), preflop style, and decision quality.

  python -m tools.compare_runs logs/old-ensemble6-hands-20261213.jsonl logs/hands-20261213.jsonl ...

Decision quality uses the grader's option values, which each hand record keeps under "learning".
It works at the level of fold / passive (check or call) / raise, where a raise is worth the best
of the raise options (raise_half, raise_pot, all_in). Per decision it reports:
  * best-move rate: how often we chose the category the grader valued highest;
  * regret: best category value minus the chosen category's, in big blinds.
Sizing is left out on purpose: deep-stacked, the grader credits a pot raise with the shove's
value (DECISIONS.md section 4), so per-size regret mostly measures that optimism.
The grader is a model; in hands without a showdown it judges with what we knew at the time.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

CATS = {"fold": ("fold",), "passive": ("passive",), "raise": ("raise_half", "raise_pot", "all_in")}


def chosen_category(action: str) -> str:
    if action == "fold":
        return "fold"
    if action in ("call", "check"):
        return "passive"
    return "raise"  # raise, all_in


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def summarise(path: str, bb: int = 20) -> dict:
    recs = load(path)
    dealt = [r for r in recs if r.get("dealt")]
    nets = [(r.get("net") or 0) / bb for r in dealt]
    n = len(nets)
    mean = sum(nets) / n if n else 0.0
    sd = math.sqrt(sum((x - mean) ** 2 for x in nets) / (n - 1)) if n > 1 else 0.0
    out = {"run": path, "hands": n, "chips": sum(r.get("net") or 0 for r in dealt),
           "bb100": 100 * mean, "bb100_se": 100 * sd / math.sqrt(n) if n else 0.0}

    vpip = pfr = first_in = limps = opens = played = 0
    for r in dealt:
        pre = [d for d in r.get("decisions") or [] if d["street"] == "preflop"]
        if not pre:
            continue
        played += 1
        acts = [d["action"] for d in pre]
        vpip += any(a in ("call", "raise", "all_in") for a in acts)
        pfr += any(a in ("raise", "all_in") for a in acts)
        d0 = pre[0]
        if d0.get("meta", {}).get("context", "").endswith("unopened") and (d0.get("to_call") or 0) > 0:
            first_in += 1
            limps += d0["action"] == "call"
            opens += d0["action"] in ("raise", "all_in")
    out.update(vpip=vpip / max(1, played), pfr=pfr / max(1, played),
               limp=limps / max(1, first_in), open=opens / max(1, first_in))

    by_street: dict[str, list[tuple[bool, float]]] = defaultdict(list)
    for r in dealt:
        for d, lr in zip(r.get("decisions") or [], r.get("learning") or []):
            vals = lr.get("values") or {}
            cat_vals = {c: max(vals[o] for o in opts if o in vals) for c, opts in CATS.items()
                        if any(o in vals for o in opts)}
            if not cat_vals:
                continue
            best = max(cat_vals, key=cat_vals.get)
            mine = chosen_category(d["action"])
            if mine not in cat_vals:
                continue
            by_street[d["street"]].append((mine == best, (cat_vals[best] - cat_vals[mine]) / bb))
    allq = [q for qs in by_street.values() for q in qs]
    out["decisions"] = len(allq)
    out["best_rate"] = sum(ok for ok, _ in allq) / max(1, len(allq))
    out["regret_bb"] = sum(g for _, g in allq) / max(1, len(allq))
    out["by_street"] = {s: (len(q), sum(ok for ok, _ in q) / len(q), sum(g for _, g in q) / len(q))
                        for s, q in by_street.items()}
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    a = p.parse_args(argv)
    rows = [summarise(f) for f in a.files]
    print(f"{'run':44s} {'hands':>5s} {'chips':>7s} {'bb/100':>14s}  {'VPIP':>4s} {'PFR':>4s} {'limp':>4s} {'open':>4s}"
          f"  {'dec':>4s} {'best':>5s} {'regret':>7s}")
    for o in rows:
        print(f"{o['run'][-44:]:44s} {o['hands']:5d} {o['chips']:7d} {o['bb100']:+7.0f} +-{1.96 * o['bb100_se']:4.0f}"
              f"  {o['vpip']:4.0%} {o['pfr']:4.0%} {o['limp']:4.0%} {o['open']:4.0%}"
              f"  {o['decisions']:4d} {o['best_rate']:5.0%} {o['regret_bb']:6.1f}bb")
    print("\nby street (decisions, best-move rate, mean regret in bb):")
    for o in rows:
        print(f"  {o['run'][-44:]:44s} " + "  ".join(
            f"{s} {n} {b:.0%} {g:.1f}" for s, (n, b, g) in sorted(o["by_street"].items(),
                                                                  key=lambda kv: ("preflop", "flop", "turn", "river").index(kv[0]))))
    print("\nbb/100 shows a 95% interval. 'best' and 'regret' are judged by the grader (one step deep).")


if __name__ == "__main__":
    main()
