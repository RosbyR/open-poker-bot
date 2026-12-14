"""Build the imitation policy from the Pluribus hand histories.

  python -m tools.build_policy                       # -> data/policy_pluribus.json
  python -m tools.build_policy --actor Pluribus --root external/phh-pluribus --out data/policy_pluribus.json

Prints a few sanity numbers (VPIP / PFR by position) so the table can be checked against
what is known about Pluribus's play.
"""

from __future__ import annotations

import argparse
import random
import time
from collections import Counter, defaultdict

from datasets.phh import iter_dataset
from learning.imitation import ImitationPolicy


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="external/phh-pluribus")
    p.add_argument("--actor", default="Pluribus")
    p.add_argument("--out", default="data/policy_pluribus.json")
    a = p.parse_args(argv)
    t0 = time.time()
    decisions = list(iter_dataset(a.root))
    pol = ImitationPolicy.build(decisions, a.actor, rng=random.Random(0))
    pol.save(a.out)
    print(f"{len(decisions)} decisions, {pol.meta['decisions']}, {time.time() - t0:.0f}s -> {a.out}")

    # VPIP / PFR by position for the reference player: first preflop decision of each hand
    seen, vpip, pfr, hands = set(), Counter(), Counter(), Counter()
    for d in decisions:
        if d["actor"] != a.actor or d["street"] != "preflop" or d["hand_id"] in seen:
            continue
        seen.add(d["hand_id"])
        hands[d["position"]] += 1
        if d["action"] != "fold" and not (d["position"] == "BB" and d["action"] == "passive" and d["to_call"] == 0):
            vpip[d["position"]] += 1
        if d["action"] in ("raise_half", "raise_pot", "all_in"):
            pfr[d["position"]] += 1
    print(f"{a.actor}, first preflop action:  position  hands  VPIP  PFR")
    for pos in ("UTG", "HJ", "CO", "BTN", "SB", "BB"):
        if hands[pos]:
            print(f"   {pos:4s} {hands[pos]:6d}  {vpip[pos] / hands[pos]:5.1%}  {pfr[pos] / hands[pos]:5.1%}")
    by = defaultdict(Counter)
    for d in decisions:
        if d["actor"] == a.actor and d["street"] != "preflop":
            by[d["to_call"] > 0][d["action"]] += 1
    for facing, c in by.items():
        tot = sum(c.values())
        print(f"   postflop {'facing a bet' if facing else 'checked to'}: " +
              ", ".join(f"{k} {v / tot:.0%}" for k, v in c.most_common()))


if __name__ == "__main__":
    main()
