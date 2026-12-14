"""Fit opponent profiles from our Open Poker hand logs, for the simulator's ProfileBot.

  python -m tools.fit_profiles            # all logs/*hands-*.jsonl -> data/opponent_profiles.json

Per opponent (by bot name), frequencies over the decisions where each was possible:
  open      raise when nobody has raised yet           limp   call when nobody has raised yet
  cont_pre  continue (call or raise) facing a raise    raise_pre  re-raise facing a raise
  bet_post  bet when checked to (flop/turn/river)      fold_post  fold facing a bet
  raise_post  raise facing a bet
plus VPIP / PFR per hand. Each opponent is shrunk toward the pool (all opponents together) with
PRIOR_N pseudo-decisions, so a bot seen in 10 hands is mostly "a typical Open Poker bot".

Older logs (before the street-label fix) file each street's closing action under the next
street. They are repaired here: the first action carrying a new street label closed the old one.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

STREETS = ("preflop", "flop", "turn", "river")
PRIOR_N = 15.0
FIELDS = {  # stat -> (numerator event, denominator event)
    "open": ("open", "unopened"), "limp": ("limp", "unopened"),
    "cont_pre": ("cont_pre", "faced_raise"), "raise_pre": ("raise_pre", "faced_raise"),
    "bet_post": ("bet_post", "checked_to"), "fold_post": ("fold_post", "faced_bet"),
    "raise_post": ("raise_post", "faced_bet"),
    "vpip": ("vpip", "hands"), "pfr": ("pfr", "hands"),
}


def repaired_actions(rec: dict) -> list[dict]:
    acts = [dict(a) for a in rec.get("actions", [])]
    if any("facing_aggr" in a for a in acts):
        return acts  # logged after the fix
    cur = 0
    for i, a in enumerate(acts):
        lab = a.get("street")
        idx = STREETS.index(lab) if lab in STREETS else 4  # "showdown"
        if idx > cur:
            prev_lab = acts[i - 1].get("street") if i else "preflop"
            if prev_lab != lab:  # first action with the new label: it closed street `cur`
                a["street"] = STREETS[cur]
                cur = min(idx, 3)
                continue
        a["street"] = STREETS[min(cur, 3)]
    return acts


def count_events(recs) -> dict[str, dict[str, float]]:
    ev: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for rec in recs:
        me = rec.get("my_seat")
        acts = repaired_actions(rec)
        street = None
        street_max, commits, raises = 20, {}, 0
        seen: dict[str, set] = defaultdict(set)
        for a in acts:
            if a.get("street") != street:
                street = a.get("street")
                street_max, commits = (20, {}) if street == "preflop" else (0, {})
            seat, name, act = a.get("seat"), a.get("name"), a.get("action")
            prev = commits.get(seat, 0)
            if street == "preflop" and not commits and seat is not None:
                pass
            facing = prev < street_max
            if name and seat != me:
                e = ev[name]
                if "hand" not in seen[name]:
                    seen[name].add("hand")
                    e["hands"] += 1
                aggressive = act in ("raise", "all_in") and (a.get("delta") or 0) + prev > street_max
                if street == "preflop":
                    if raises == 0:
                        e["unopened"] += 1
                        e["open"] += aggressive
                        e["limp"] += act == "call"
                    else:
                        e["faced_raise"] += 1
                        e["cont_pre"] += act != "fold"
                        e["raise_pre"] += aggressive
                    if act in ("call", "raise", "all_in") and "vpip" not in seen[name]:
                        seen[name].add("vpip")
                        e["vpip"] += 1
                    if aggressive and "pfr" not in seen[name]:
                        seen[name].add("pfr")
                        e["pfr"] += 1
                else:
                    if facing:
                        e["faced_bet"] += 1
                        e["fold_post"] += act == "fold"
                        e["raise_post"] += aggressive
                    else:
                        e["checked_to"] += 1
                        e["bet_post"] += aggressive
            commits[seat] = prev + (a.get("delta") or 0)
            if commits[seat] > street_max:
                if street == "preflop" and act in ("raise", "all_in"):
                    raises += 1
                street_max = commits[seat]
    return ev


def rates(e: dict, prior: dict | None) -> dict[str, float]:
    out = {}
    for stat, (num, den) in FIELDS.items():
        n, d = e.get(num, 0.0), e.get(den, 0.0)
        if prior is None:
            out[stat] = n / d if d else 0.0
        else:
            out[stat] = (n + PRIOR_N * prior[stat]) / (d + PRIOR_N)
    return out


def main(argv=None):
    argv = list(argv if argv is not None else sys.argv[1:])
    out = Path("data/opponent_profiles.json")
    paths = argv or sorted(Path("logs").glob("*hands-*.jsonl"))
    recs = [json.loads(l) for p in paths for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]
    ev = count_events(recs)
    pool_e: dict[str, float] = defaultdict(float)
    for e in ev.values():
        for k, v in e.items():
            pool_e[k] += v
    pool = rates(pool_e, None)
    bots = {n: {**rates(e, pool), "hands": int(e.get("hands", 0))} for n, e in ev.items()}
    out.write_text(json.dumps({"pool": {**pool, "hands": int(pool_e["hands"])}, "bots": bots,
                               "source_hands": len(recs)}, indent=1), encoding="utf-8")
    print(f"{len(recs)} hands, {len(bots)} opponents -> {out}")
    cols = list(FIELDS)
    print(f"{'':22s} {'hands':>5s} " + " ".join(f"{c:>9s}" for c in cols))
    print(f"{'POOL':22s} {int(pool_e['hands']):5d} " + " ".join(f"{pool[c]:9.2f}" for c in cols))
    for n, b in sorted(bots.items(), key=lambda kv: -kv[1]["hands"])[:15]:
        print(f"{n[:22]:22s} {b['hands']:5d} " + " ".join(f"{b[c]:9.2f}" for c in cols))


if __name__ == "__main__":
    main()
