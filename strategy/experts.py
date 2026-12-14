"""The experts. Each maps (context, shared features) to a distribution over ABSTRACT actions.

Experts are deliberately simple, distinct styles: the learner's job is to find which style is
right in which context, not for any one expert to be good everywhere.
An expert may abstain in a spot (`applies` returns False); for example the range expert only
plays preflop, so it only takes part in preflop learners.
"""

from __future__ import annotations

import random
from pathlib import Path

from learning.imitation import ImitationPolicy, hs_bucket, keys

from .base import DecisionContext
from .ranges import RangeChart

DEFAULT_POLICY = Path(__file__).resolve().parent.parent / "data" / "policy_pluribus.json"


def _d(**kw) -> dict[str, float]:
    z = sum(kw.values())
    return {k: v / z for k, v in kw.items() if v > 0}


OWN_PREFLOP = ("range", "pluribus")  # experts with their own preflop play (chart, data)


OPEN_PRICE = 0.4  # calling a full big blind into 1.5 bb: the price every non-blind opener faces


def no_open_limp(dist: dict[str, float], ctx: DecisionContext, f: dict | None = None) -> dict[str, float]:
    """Raise or fold, never limp, in an unopened pot (limpers ahead or not, small blind included).

    The equity experts see 'call the big blind' as a cheap call and say "passive" whenever equity
    beats that price. Live, that limped Q9o from the HJ (then called a raise 4-way) and completed
    7-2o and 3-4o from the SB. Run 4 had 31 open-limps in 264 hands.

    The first fix (passive -> fold) only made us tighter: VPIP 18-22% and PFR 5-9% against a
    pool at 42% / 19%. The grader valued opening these hands well above folding (A5o HJ +139,
    QJo HJ +80, 2-4s SB +17 against +3.6 for a limp). So an expert that would play the hand now
    opens it (or isolates the limpers) with a small raise, and one that would not still folds.

    In the small blind, completing costs half a blind into 1.5, so nearly every hand "beats the
    price" there (the sim opened 88% of SB hands). There a hand must also beat OPEN_PRICE, the
    price any other opener faces; otherwise the limp becomes a fold."""
    if (ctx.street != "preflop" or ctx.preflop_raises > 0 or ctx.to_call <= 0
            or not dist.get("passive")):
        return dist
    out = dict(dist)
    target = "raise_half"
    if ctx.position == "SB" and f is not None and f.get("eq", 1.0) < OPEN_PRICE:
        target = "fold"
    out[target] = out.get(target, 0.0) + out.pop("passive")
    return out


class Expert:
    name = "expert"

    def applies(self, ctx: DecisionContext) -> bool:
        return True

    def advise(self, ctx: DecisionContext, f: dict) -> dict[str, float]:  # pragma: no cover
        raise NotImplementedError


class RangeExpert(Expert):
    """Your preflop chart (ranges.toml). Deterministic: in range -> act, else fold."""

    name = "range"

    def __init__(self, chart: RangeChart):
        self.chart = chart

    def applies(self, ctx):
        return ctx.street == "preflop"

    def situation(self, ctx) -> str:
        if ctx.preflop_raises <= 0:
            return "unopened"
        if ctx.preflop_raises == 1:
            return "vs_raise"
        return "vs_3bet"

    COMMIT_SHARE = 0.4  # a raise that costs this share of our stack is played as a shove

    def advise(self, ctx, f):
        cls, pos = f["hand_class"], ctx.position
        sit = self.situation(ctx)
        if sit != "unopened" and ctx.to_call >= self.COMMIT_SHARE * max(ctx.my_stack, 1):
            # Live 2026-12-13: a 300 bb preflop shove was "facing one raise", so the flat-call
            # list (JJ-22, KTs+ ...) applied: the chart would have called it off with 22.
            if self.chart.contains("four_bet", pos, cls):
                return _d(all_in=1)
            allin = self.chart.get("call_allin", pos) or self.chart.get("four_bet", pos)
            return _d(passive=1) if cls in allin else _d(fold=1)
        if sit == "unopened":
            if self.chart.contains("open", pos, cls):
                return _d(raise_half=1)
            return _d(fold=1)  # fold becomes check when checking is free (BB)
        if sit == "vs_raise":
            if self.chart.contains("three_bet", pos, cls):
                return _d(raise_pot=1)
            if self.chart.contains("call_raise", pos, cls):
                return _d(passive=1)
            return _d(fold=1)
        if self.chart.contains("four_bet", pos, cls):
            return _d(all_in=1) if f["spr"] < 4 else _d(raise_pot=1)
        if self.chart.contains("call_3bet", pos, cls):
            return _d(passive=1)
        return _d(fold=1)


class PotOddsExpert(Expert):
    """Calls when equity beats the price, value-raises clear favourites, never bluffs."""

    name = "pot_odds"

    def advise(self, ctx, f):
        eq, need = f["eq"], f["pot_odds"]
        if f["facing"]:
            if eq >= max(0.6, need + 0.25):
                return _d(raise_half=0.5, passive=0.5)
            if eq >= need + 0.03:
                return _d(passive=1)
            return _d(fold=1)
        fair = 1.0 / (f["n_opps"] + 1)
        if eq >= 1.6 * fair and eq >= 0.4:
            return _d(raise_half=1)
        return _d(passive=1)


class ValueExpert(Expert):
    """Tight-aggressive: big bets with strong hands, cautious with medium ones."""

    name = "value"

    def advise(self, ctx, f):
        s, eq, need = f["strength"], f["eq"], f["pot_odds"]
        if s >= 0.8:
            return _d(raise_pot=0.7, all_in=0.3) if f["spr"] < 2 else _d(raise_pot=1)
        if s >= 0.62:
            return _d(passive=0.6, raise_half=0.4) if f["facing"] else _d(raise_half=1)
        if f["facing"]:
            return _d(passive=1) if eq >= need + 0.08 else _d(fold=1)
        return _d(passive=1)


class AggressorExpert(Expert):
    """Loose-aggressive: bets when checked to, bluff-raises some, calls wide."""

    name = "aggressor"

    def advise(self, ctx, f):
        s, eq, need = f["strength"], f["eq"], f["pot_odds"]
        if not f["facing"]:
            if s >= 0.5:
                return _d(raise_half=0.6, raise_pot=0.3, passive=0.1)
            return _d(raise_half=0.5, passive=0.5)
        if s >= 0.7:
            return _d(raise_pot=0.7, passive=0.3)
        if eq >= need:
            return _d(passive=0.8, raise_pot=0.2)
        return _d(fold=0.7, raise_pot=0.3)


class CautiousExpert(Expert):
    """Pot control: checks most hands, raises only the nuts-ish, needs a margin to call."""

    name = "cautious"

    def advise(self, ctx, f):
        s, eq, need = f["strength"], f["eq"], f["pot_odds"]
        if not f["facing"]:
            return _d(raise_half=1) if s >= 0.85 else _d(passive=1)
        if s >= 0.9:
            return _d(raise_pot=1)
        if eq >= need + 0.15:
            return _d(passive=1)
        return _d(fold=1)


class ShortStackExpert(Expert):
    """Push/fold once the stack-to-pot ratio is low; otherwise plays like a pot-odds caller."""

    name = "push_fold"

    def advise(self, ctx, f):
        s, eq, need = f["strength"], f["eq"], f["pot_odds"]
        if f["spr"] <= 3:
            if s >= 0.55 or (f["facing"] and eq >= need):
                return _d(all_in=1)
            return _d(fold=1)
        if f["facing"]:
            return _d(passive=1) if eq >= need + 0.05 else _d(fold=1)
        return _d(passive=1)


class ModelEVExpert(Expert):
    """Plays the action with the best estimate from the scoring value model, using only what
    is known at decision time. Off by default: it is graded by (nearly) its own model, so it
    tends to win the vote by construction. Useful as a ceiling when comparing experts."""

    name = "model_ev"

    def __init__(self, value_model, options_fn):
        self.vm = value_model
        self.options_fn = options_fn

    def advise(self, ctx, f):
        snap, options = self.options_fn(ctx, f)
        vals = self.vm.option_values(snap, options)
        best = max(vals, key=vals.get)
        return _d(**{best: 1})


class ImitationExpert(Expert):
    """Plays like a reference player: the action frequencies of Pluribus (Brown & Sandholm 2019)
    in this situation, from its 10,000 published hands (learning/imitation.py). Near-equilibrium
    play, so hard to exploit; it does not adapt to opponents. That is the other experts' job, and
    the learner decides per context how much to trust each."""

    name = "pluribus"

    def __init__(self, policy: ImitationPolicy, rng: random.Random | None = None, hs_sims: int = 200):
        self.policy = policy
        self.rng = rng or random.Random()
        self.hs_sims = hs_sims

    def advise(self, ctx, f):
        hs = None if ctx.street == "preflop" else hs_bucket(ctx.hole_cards, ctx.board, self.rng, self.hs_sims)
        ks = keys(ctx.street, ctx.position, ctx.in_position, ctx.preflop_raises, ctx.hole_cards, ctx.board,
                  ctx.to_call, ctx.pot, len(ctx.active_opponents), hs)
        p = self.policy.dist(ks)
        if ctx.to_call <= 0:  # folding when checking is free is never better than checking
            p = dict(p, passive=p["passive"] + p["fold"], fold=0.0)
        return {a: v for a, v in p.items() if v > 0}


def load_policy(path: str | Path | None = None) -> ImitationPolicy | None:
    path = Path(path) if path else DEFAULT_POLICY
    return ImitationPolicy.load(path) if path.exists() else None


def default_experts(chart: RangeChart, policy: ImitationPolicy | None | str = "default") -> list[Expert]:
    experts: list[Expert] = [RangeExpert(chart), PotOddsExpert(), ValueExpert(), AggressorExpert(),
                             CautiousExpert(), ShortStackExpert()]
    if policy == "default":
        policy = load_policy()
    if policy is not None:
        experts.append(ImitationExpert(policy))
    return experts
