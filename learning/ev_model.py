"""Estimated value of each candidate action: the loss that decides which expert was "correct".

At each decision we store a snapshot: cards, pot, to_call, stacks, opponents and their
preflop-implied ranges, plus the concrete action each abstract action maps to.
At hand end we score each option with this one-step model, relative to folding (= 0):

  check      eq * pot
  call       eq * (pot + c) - c                       c = min(to_call, stack)
  raise / all-in, investing I in total (B of it beyond a call):
      each opponent folds w.p. f_j = their learned fold-to-aggression rate, shrunk toward the
      prior min(FOLD_CAP, OVERCALL * alpha), alpha = B / (pot + to_call + B) the balanced
      (MDF) rate. Uncapped, alpha -> 1 as the bet grows, so a shove "won" the pot ~85% of the
      time and the model rated all-in far above everything else.
      fold equity fe = prod_j f_j
      if called (one caller, the stickiest): eq_c against the caller's continuing range: the
      top (1 - f) of its range, ranked preflop by hand class and postflop by made-hand
      strength on this board (a caller keeps the hands that are good here); or against the
      caller's actual cards if shown
      EV = fe * pot + (1 - fe) * (eq_c * pot_called - I_eff)

Hindsight: opponent cards shown at showdown replace their range, and the opponent model has
already absorbed this hand. Losses are normalised per decision: (best EV - EV(option)) /
(best EV - worst EV), which lies in [0, 1].

Deep stacks (SPR > 3): the pot-size bet is credited with max(itself, all-in), see option_values.

Known limits (documented in DECISIONS.md): one-step lookahead (no future streets of betting),
the postflop continuing range ranks made hands only (draws count as weak), a single caller is
assumed when raising, and the fold rate is pooled over bet sizes.
"""

from __future__ import annotations

import math
import random

from engine.cards import parse_cards
from engine.equity import equity
from engine.evaluator import evaluate
from engine.preflop import hand_class, top_percent

from .opponent_model import OpponentModel

RAISE_PCT = 0.15   # an opponent who raised preflop: top 15%
CALL_PCT = 0.35    # an opponent who called preflop: top 35%
OVERCALL = 0.8     # opponents fold less than the balanced rate alpha ...
FOLD_CAP = 0.75    # ... and at most 3/4 of the time a priori, however big the bet
DEEP_SPR = 3.0     # above this stack-to-pot ratio, a pot-size bet is credited with the shove's value
VALUE_EQ = 0.5     # ... but only postflop, and only when we're ahead of the field


def fold_prior(alpha: float) -> float:
    return min(FOLD_CAP, OVERCALL * alpha)


def preflop_range_pct(preflop_action: str | None) -> float:
    if preflop_action in ("raise", "all_in"):
        return RAISE_PCT
    if preflop_action == "call":
        return CALL_PCT
    return 1.0


def range_spec(pct: float):
    return None if pct >= 0.999 else top_percent(pct)


_ALL_PAIRS = [(a, b) for a in range(52) for b in range(a + 1, 52)]
_POOL_CACHE: dict = {}


def _ranked_pool(range_pct: float, board: tuple, dead: frozenset) -> list:
    """Live combos of the preflop-implied range, strongest made hand on this board first."""
    key = (round(range_pct, 4), board, dead)
    pool = _POOL_CACHE.get(key)
    if pool is None:
        classes = top_percent(range_pct) if range_pct < 0.999 else None
        board_l = list(board)
        scored = [
            (evaluate([a, b] + board_l), (a, b))
            for a, b in _ALL_PAIRS
            if a not in dead and b not in dead and (classes is None or hand_class(a, b) in classes)
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        pool = [cb for _, cb in scored]
        if len(_POOL_CACHE) > 64:
            _POOL_CACHE.clear()
        _POOL_CACHE[key] = pool
    return pool


# How much of its range an opponent keeps with each postflop action. Bets first in scale with
# size; a raise over someone else's bet is much stronger, with fewer bluffs. (Until 2026-12-13
# every bet or raise kept 55% with 25% bluffs. Live, top pair with a weak kicker then saw "34%
# equity" against a flop check-raise followed by a turn shove, called, and lost 2,562 to a set.)
BET_KEEP_SMALL = 0.65   # bet up to half the pot
BET_KEEP = 0.5          # bet up to the pot
BET_KEEP_BIG = 0.35     # overbet or all-in
RAISE_KEEP = 0.35       # raise over a bet
RAISE_KEEP_ALLIN = 0.25  # all-in over a bet
CALL_KEEP = 0.8         # call
BLUFF_SHARE = 0.25      # of a narrowed range, the weakest hands (bluffs) rather than the strongest ...
RAISE_BLUFF_SHARE = 0.1  # ... but few once the opponent has raised over a bet
START_POT = 30          # blinds; history entries carry the chips each action added ("delta")
MIN_KEEP = 0.03


def _postflop_read(history: list[dict], seat) -> tuple[float, float]:
    keep, bluff = 1.0, BLUFF_SHARE
    pot = START_POT
    for a in history or []:
        delta = a.get("delta") or 0
        if a.get("seat") == seat and a.get("street") not in (None, "preflop"):
            act = a.get("action")
            if act in ("raise", "all_in"):
                if a.get("facing_aggr"):
                    keep *= RAISE_KEEP_ALLIN if act == "all_in" else RAISE_KEEP
                    bluff = RAISE_BLUFF_SHARE
                else:
                    r = delta / max(pot, 1)
                    keep *= BET_KEEP_SMALL if r <= 0.55 else BET_KEEP if r <= 1.05 and act != "all_in" else BET_KEEP_BIG
            elif act == "call":
                keep *= CALL_KEEP
        pot += max(0, int(delta))
    return max(keep, MIN_KEEP), bluff


def postflop_keep(history: list[dict], seat) -> float:
    """How much of its preflop range an opponent still holds, after its postflop actions."""
    return _postflop_read(history, seat)[0]


def postflop_bluff_share(history: list[dict], seat) -> float:
    """Which part of that narrowed range is bluffs: fewer once it has raised over a bet."""
    return _postflop_read(history, seat)[1]


def narrowed_range(range_pct: float, keep: float, board: list[int], dead: set[int], bluff: float = BLUFF_SHARE):
    """An opponent's range after postflop action: of its live combos ranked by made-hand
    strength on this board, the top keep*(1-BLUFF_SHARE) plus the bottom keep*BLUFF_SHARE.
    Before, equity was always against the preflop range, so top pair called a river raise on
    a board where the flush had just come in with "82% equity"."""
    if keep >= 0.999 or not board:
        return range_spec(range_pct)
    pool = _ranked_pool(range_pct, tuple(board), frozenset(dead))
    if not pool:
        return range_spec(range_pct)
    n = max(1, math.ceil(keep * len(pool)))
    n_bluff = int(n * bluff)
    return pool[: n - n_bluff] + (pool[-n_bluff:] if n_bluff else [])


def continuing_range(range_pct: float, fold: float, board: list[int], dead: set[int]):
    """The part of a range that calls a raise: its top (1 - fold) fraction.
    Preflop: by hand class (Chen order). Postflop: every live combo of the preflop range,
    ranked by made-hand strength with this board, best first."""
    keep = max(0.03, 1.0 - fold)
    if not board:
        return range_spec(max(0.03, range_pct * keep))
    pool = _ranked_pool(range_pct, tuple(board), frozenset(dead))
    if not pool:
        return range_spec(range_pct)
    return pool[: max(1, math.ceil(keep * len(pool)))]


def would_continue(cards: tuple, range_pct: float, fold: float, board: list[int], dead: set[int]) -> bool:
    """Is this known hand in the part of its range that continues against a raise?
    The same ranking as continuing_range: preflop by hand class, postflop by made hand on this board."""
    keep = max(0.03, 1.0 - fold)
    if not board:
        return hand_class(*cards) in top_percent(max(0.03, range_pct * keep))
    pool = _ranked_pool(range_pct, tuple(board), frozenset(dead))
    if not pool:
        return True
    # compare strengths, not membership: the shown hand may lie outside the range we assumed
    weakest = pool[max(1, math.ceil(keep * len(pool))) - 1]
    return evaluate(list(cards) + list(board)) >= evaluate(list(weakest) + list(board))


class ValueModel:
    def __init__(self, opp_model: OpponentModel, sims: int = 300, rng: random.Random | None = None):
        self.opp = opp_model
        self.sims = sims
        self.rng = rng or random.Random()

    def option_values(self, snap: dict, options: dict[str, dict], shown: dict | None = None) -> dict[str, float]:
        """options: abstract -> {"action", "amount"}. Returns abstract -> EV in chips."""
        shown = {int(k): v for k, v in (shown or {}).items()}
        hero = parse_cards(snap["hole"])
        board = parse_cards(snap["board"])
        opps = snap["opponents"]
        specs = []
        dead0 = set(hero) | set(board)
        for o in opps:
            cards = shown.get(int(o["seat"]))
            if cards and len(cards) == 2:
                specs.append(tuple(parse_cards(cards)))
            else:
                specs.append(narrowed_range(o["range_pct"], o.get("keep", 1.0), board, dead0,
                                            o.get("bluff", BLUFF_SHARE)))
        if not specs:
            specs = [None]
        pot, to_call = snap["pot"], snap["to_call"]
        my_commit, stack = snap["my_commit"], snap["my_stack"]

        field = specs
        if snap.get("street") == "preflop" and opps:
            # as in strategy/features.equity_field: shown or entered players, plus one caller
            # (top 35%) standing in for everyone still to act
            entered = [sp for sp, o in zip(specs, opps) if isinstance(sp, tuple) or o["range_pct"] < 0.999]
            field = entered + ([range_spec(CALL_PCT)] if len(entered) < len(opps) else [])
        eq_all = equity(hero, board, field or [None], self.sims, self.rng)
        cache: dict[tuple, float] = {}
        out: dict[str, float] = {}
        for abstract, opt in options.items():
            key = (opt["action"], opt.get("amount"))
            if key not in cache:
                cache[key] = self._value(opt, hero, board, opps, specs, eq_all, pot, to_call, my_commit, stack)
            out[abstract] = cache[key]
        # One step deep, a shove collects all of its value now, while a smaller bet's value on
        # later streets isn't counted: with bottom two pair on the flop, all-in scored +799 vs
        # +201 for a pot-size bet. Deep (SPR > DEEP_SPR), a pot-size bet keeps the option to get
        # the rest in later, so it's credited with at least the shove's value.
        # Only for value hands after the flop. Applied everywhere, it made raise_pot best in
        # 120 of 580 preflop and 39 of 166 flop decisions (runs 10-12), mostly through shoves
        # that looked good because shown hands fold; the aggressor took ~100% of the flop
        # weight and KTo raised 947 with top pair into a limper's overbet (run 12).
        if (snap.get("street") != "preflop" and eq_all > VALUE_EQ
                and stack / max(pot + to_call, 1) > DEEP_SPR and "raise_pot" in out and "all_in" in out
                and options["raise_pot"]["action"] == "raise"):
            out["raise_pot"] = max(out["raise_pot"], out["all_in"])
        return out

    def _value(self, opt, hero, board, opps, specs, eq_all, pot, to_call, my_commit, stack) -> float:
        a = opt["action"]
        if a == "fold":
            return 0.0
        if a == "check":
            return eq_all * pot
        if a == "call":
            c = min(to_call, stack)
            return eq_all * (pot + c) - c
        # raise / all_in
        if a == "all_in":
            invest = stack
        else:
            invest = min(int(opt.get("amount") or 0) - my_commit, stack)
        invest = max(invest, 0)
        if invest <= to_call:  # an all-in for less than a call is just a call
            c = min(to_call, stack)
            return eq_all * (pot + c) - c
        raise_part = invest - to_call
        alpha = raise_part / (pot + to_call + raise_part)
        if not opps:
            return float(pot)
        folds = []
        dead = set(hero) | set(board)
        for o, sp in zip(opps, specs):
            f = 0.0 if o.get("stack", 1) <= 0 else self.opp.fold_prob(o.get("name"), fold_prior(alpha))
            if isinstance(sp, tuple) and o.get("stack", 1) > 0:
                # Hindsight: the hand is known, so whether it calls is known too. Before, a
                # shown hand always "called": K7o shoving UTG scored +808 because someone
                # showed 6-4o. Preflop shoves rated profitable: 33% with shown cards, 16% without.
                f_eff = 1.0 - o.get("keep", 1.0) * (1.0 - f)
                f = 0.0 if would_continue(sp, o["range_pct"], f_eff, board, dead) else 1.0
            folds.append(f)
        fe = 1.0
        for f in folds:
            fe *= f
        ci = min(range(len(opps)), key=lambda i: folds[i])  # the stickiest opponent calls
        caller, f_c = opps[ci], folds[ci]
        spec = specs[ci]
        if not isinstance(spec, tuple):
            spec = continuing_range(caller["range_pct"], 1.0 - caller.get("keep", 1.0) * (1.0 - f_c), board, dead)
        eq_c = equity(hero, board, [spec], self.sims, self.rng)
        caller_add = invest - to_call if to_call > 0 else invest
        caller_add = max(0, min(caller_add, int(caller.get("stack", caller_add))))
        invest_eff = caller_add + (to_call if to_call > 0 else 0)
        pot_called = pot + invest_eff + caller_add
        return fe * pot + (1.0 - fe) * (eq_c * pot_called - invest_eff)


def normalised_losses(values: dict[str, float]) -> dict[str, float]:
    best, worst = max(values.values()), min(values.values())
    spread = best - worst
    if spread <= 1e-9:
        return {k: 0.0 for k in values}
    return {k: (best - v) / spread for k, v in values.items()}


def expert_loss(dist: dict[str, float], option_losses: dict[str, float]) -> float:
    """Expected loss of the expert's whole distribution ("mixed")."""
    z = sum(dist.values()) or 1.0
    return sum(p * option_losses.get(a, 1.0) for a, p in dist.items()) / z


def modal_loss(dist: dict[str, float], option_losses: dict[str, float]) -> float:
    """Loss of the expert's most likely action ("mode"); ties share the loss equally.

    The vote is deterministic, so an expert counts through the action it pushes the vote toward.
    Scored on its whole distribution, a hedger ("fold 70% / raise 30%") always has some mass on
    the right action. Its loss then stays a little below every single-action expert's, and KT gave
    it 100% of every preflop context, while the vote followed its majority action, fold.
    See DECISIONS.md section 4."""
    if not dist:
        return 1.0
    top = max(dist.values())
    acts = [a for a, p in dist.items() if p >= top - 1e-9]
    return sum(option_losses.get(a, 1.0) for a in acts) / len(acts)
