"""An imitation policy: how a reference player acted, as a smoothed frequency table.

Built from hand histories (datasets/phh.py) and used two ways: as an expert in the ensemble
(strategy/experts.ImitationExpert) and as simulated opponents (sim/bots.ImitationBot).

Decisions are keyed by features the live bot can compute too, from most to least specific:
  preflop   pre|<position>|<situation>|<hand class>   ->  pre|<situation>|<hand class>
            ->  pre|<situation>|q<strength decile>     ->  pre|<situation>
  postflop  <street>|<IP/OOP>|<facing>|<hu/mw>|h<hs>  ->  <street>|<facing>|h<hs>
            ->  post|<facing>|h<hs>                   ->  post|<facing>
  situation  unopened / vs_raise / vs_3bet (preflop raises so far)
  facing     none / small / medium / large: price to call, to_call / (pot + to_call),
             cut at 0.26 (about a half-pot bet) and 0.34 (about a pot-size bet)
  hs         heads-up equity against one random hand, in tenths (0..9)

The distribution at a key is a hierarchical Dirichlet estimate: counts at that key plus K
pseudo-counts spread like the next level in the chain. With a `fallback` table (all players),
the chain interleaves: reference player at key k, all players at key k, reference player at
key k+1, ... (see chain()).
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from engine.cards import parse_cards
from engine.equity import equity
from engine.preflop import RANKED_CLASSES, combos, hand_class

ACTIONS = ("fold", "passive", "raise_half", "raise_pot", "all_in")
K = 5.0  # pseudo-counts given to the coarser level

# class -> strength decile by cumulative combos in Chen order (0 = top 10% of hands)
_DECILE: dict[str, int] = {}
_acc = 0
for _c in RANKED_CLASSES:
    _DECILE[_c] = min(9, int(10 * _acc / 1326))
    _acc += combos(_c)


def situation(preflop_raises: int) -> str:
    return "unopened" if preflop_raises <= 0 else "vs_raise" if preflop_raises == 1 else "vs_3bet"


def facing_bucket(to_call: int, pot: int) -> str:
    if to_call <= 0:
        return "none"
    r = to_call / max(pot + to_call, 1)
    return "small" if r <= 0.26 else "medium" if r <= 0.34 else "large"


def hs_bucket(hole: list[str], board: list[str], rng: random.Random, sims: int = 200) -> int:
    e = equity(parse_cards(hole), parse_cards(board), [None], sims, rng)
    return min(9, int(e * 10))


def keys(street: str, position: str, in_position: bool, preflop_raises: int, hole: list[str],
         board: list[str], to_call: int, pot: int, n_opps: int, hs: int | None) -> list[str]:
    if street == "preflop":
        h = parse_cards(hole)
        cls = hand_class(h[0], h[1])
        sit = situation(preflop_raises)
        return [f"pre|{position}|{sit}|{cls}", f"pre|{sit}|{cls}", f"pre|{sit}|q{_DECILE[cls]}", f"pre|{sit}"]
    fb = facing_bucket(to_call, pot)
    ip = "IP" if in_position else "OOP"
    hu = "hu" if n_opps <= 1 else "mw"
    return [f"{street}|{ip}|{fb}|{hu}|h{hs}", f"{street}|{fb}|h{hs}", f"post|{fb}|h{hs}", f"post|{fb}"]


class ImitationPolicy:
    def __init__(self, tables: dict[str, dict[str, dict[str, float]]], primary: str, fallback: str | None,
                 meta: dict | None = None):
        self.tables = tables
        self.primary = primary
        self.fallback = fallback
        self.meta = meta or {}
        self._cache: dict[tuple, dict[str, float]] = {}

    # ------------------------------------------------------------------ building
    @classmethod
    def build(cls, decisions, primary_actor: str, rng: random.Random | None = None,
              hs_sims: int = 200) -> "ImitationPolicy":
        rng = rng or random.Random(0)
        tables = {"primary": defaultdict(lambda: defaultdict(float)), "all": defaultdict(lambda: defaultdict(float))}
        n = {"primary": 0, "all": 0}
        for d in decisions:
            if len(d["hole"]) != 2:
                continue
            hs = None if d["street"] == "preflop" else hs_bucket(d["hole"], d["board"], rng, hs_sims)
            ks = keys(d["street"], d["position"], d["in_position"], d["preflop_raises"], d["hole"],
                      d["board"], d["to_call"], d["pot"], d["n_opps"], hs)
            who = ["all"] + (["primary"] if d["actor"] == primary_actor else [])
            for t in who:
                n[t] += 1
                for k in ks:
                    tables[t][k][d["action"]] += 1
        plain = {t: {k: dict(v) for k, v in tab.items()} for t, tab in tables.items()}
        return cls(plain, "primary", "all", {"primary_actor": primary_actor, "decisions": n})

    # ------------------------------------------------------------------ querying
    def chain(self, ks: list[str]) -> list[tuple[str, str]]:
        """Most specific first. At each key, the reference player's counts are backed by all
        players' counts at the same key, then by the next coarser key: what is known about this
        hand in this spot beats what is known about the reference player in general."""
        out = []
        for k in ks:
            out.append((self.primary, k))
            if self.fallback:
                out.append((self.fallback, k))
        return out

    def dist(self, ks: list[str]) -> dict[str, float]:
        key = tuple(ks)
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        p = {a: 1.0 / len(ACTIONS) for a in ACTIONS}
        for t, k in reversed(self.chain(ks)):
            c = self.tables.get(t, {}).get(k)
            if not c:
                continue
            tot = sum(c.values())
            p = {a: (c.get(a, 0.0) + K * p[a]) / (tot + K) for a in ACTIONS}
        if len(self._cache) > 50000:
            self._cache.clear()
        self._cache[key] = p
        return p

    def support(self, ks: list[str]) -> float:
        """How many of the reference player's own decisions sit at the most specific key."""
        return sum(self.tables.get(self.primary, {}).get(ks[0], {}).values())

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"meta": self.meta, "primary": self.primary, "fallback": self.fallback,
                                          "tables": self.tables}), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ImitationPolicy":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(d["tables"], d["primary"], d.get("fallback"), d.get("meta"))
