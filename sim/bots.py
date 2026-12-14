"""Opponent bots for offline simulation. Simple fixed styles that are common among real bots."""

from __future__ import annotations

import random

from engine.preflop import top_percent
from strategy.base import Decision, DecisionContext, Strategy, concretize
from strategy.features import compute_features


class Station(Strategy):
    """Calls everything, never raises."""
    name = "station"

    def decide(self, ctx):
        return concretize("passive", ctx)


class Maniac(Strategy):
    """Raises pot half the time, otherwise calls."""
    name = "maniac"

    def __init__(self, rng=None):
        self.rng = rng or random.Random()

    def decide(self, ctx):
        return concretize("raise_pot" if self.rng.random() < 0.5 else "passive", ctx)


class Nit(Strategy):
    """Plays the top 10% preflop, continues postflop only with strong hands."""
    name = "nit"
    TOP = top_percent(0.10)

    def __init__(self, rng=None):
        self.rng = rng or random.Random()

    def decide(self, ctx: DecisionContext) -> Decision:
        f = compute_features(ctx, sims=150, rng=self.rng)
        if ctx.street == "preflop":
            if f["hand_class"] in self.TOP:
                return concretize("raise_pot", ctx)
            return concretize("fold", ctx)
        if f["strength"] >= 0.8:
            return concretize("raise_pot", ctx)
        if f["facing"] and f["eq"] < f["pot_odds"] + 0.1:
            return concretize("fold", ctx)
        return concretize("passive", ctx)


class RandomBot(Strategy):
    name = "random"

    def __init__(self, rng=None):
        self.rng = rng or random.Random()

    def decide(self, ctx):
        return concretize(self.rng.choice(["fold", "passive", "passive", "raise_half", "raise_pot", "all_in"]), ctx)


# --------------------------------------------------------------------------- data-driven bots
from engine.cards import parse_cards  # noqa: E402
from engine.evaluator import evaluate  # noqa: E402
from engine.preflop import RANKED_CLASSES, combos, hand_class  # noqa: E402

_PCT: dict[str, float] = {}  # class -> share of all combos that rank above it (0 = AA)
_acc = 0
for _c in RANKED_CLASSES:
    _PCT[_c] = _acc / 1326
    _acc += combos(_c)


def made_hand_percentile(hole: list[str], board: list[str]) -> float:
    """Share of the other live two-card combos our current made hand beats (ties count half)."""
    h, b = parse_cards(hole), parse_cards(board)
    dead = set(h) | set(b)
    mine = evaluate(h + b)
    live = [c for c in range(52) if c not in dead]
    beat = tie = n = 0
    for i in range(len(live)):
        for j in range(i + 1, len(live)):
            s = evaluate([live[i], live[j]] + b)
            n += 1
            if mine > s:
                beat += 1
            elif mine == s:
                tie += 1
    return (beat + 0.5 * tie) / max(n, 1)


class ImitationBot(Strategy):
    """Samples its actions from an imitation policy (e.g. Pluribus's published hands)."""
    name = "pluribus"

    def __init__(self, policy, rng=None):
        from strategy.experts import ImitationExpert
        self.rng = rng or random.Random()
        self.expert = ImitationExpert(policy, self.rng, hs_sims=120)

    def decide(self, ctx):
        dist = self.expert.advise(ctx, {})
        acts = list(dist)
        return concretize(self.rng.choices(acts, weights=[dist[a] for a in acts])[0], ctx)


class ProfileBot(Strategy):
    """Matches an opponent profile fitted from our Open Poker logs (tools/fit_profiles.py).

    Frequencies are matched by thresholds on hand rank, so the bot acts with the right
    frequency and roughly the right hands:
      preflop  q = share of combos ranked above our hand class (0 = AA)
        nobody raised: raise if q < open, limp if q < open + limp, else fold (check in the BB)
        facing a raise: re-raise if q < raise_pre, continue if q < cont_pre, else fold
      postflop u = share of live combos our made hand beats on this board
        checked to: bet if u > 1 - 0.7·bet_post (value) or u < 0.3·bet_post (bluffs)
        facing a bet: raise if u > 1 - raise_post, fold if u < fold_post, else call
    The postflop thresholds use u over *all* combos, while real players reach the flop with
    a stronger-than-random range, so this bot is a little looser postflop than its profile."""
    name = "profile"

    def __init__(self, profile: dict, rng=None, label: str = "profile"):
        self.p = profile
        self.rng = rng or random.Random()
        self.name = label

    def decide(self, ctx):
        p = self.p
        if ctx.street == "preflop":
            h = parse_cards(ctx.hole_cards)
            q = _PCT[hand_class(h[0], h[1])]
            if ctx.preflop_raises == 0:
                if q < p["open"]:
                    return concretize("raise_half", ctx)
                if q < p["open"] + p["limp"]:
                    return concretize("passive", ctx)
                return concretize("fold", ctx)
            if q < p["raise_pre"]:
                return concretize("raise_pot", ctx)
            if q < p["cont_pre"]:
                return concretize("passive", ctx)
            return concretize("fold", ctx)
        u = made_hand_percentile(ctx.hole_cards, ctx.board)
        if ctx.to_call <= 0:
            if u > 1 - 0.7 * p["bet_post"] or u < 0.3 * p["bet_post"]:
                return concretize("raise_half" if self.rng.random() < 0.6 else "raise_pot", ctx)
            return concretize("passive", ctx)
        if u > 1 - p["raise_post"]:
            return concretize("raise_pot", ctx)
        if u < p["fold_post"]:
            return concretize("fold", ctx)
        return concretize("passive", ctx)
