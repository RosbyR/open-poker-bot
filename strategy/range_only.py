"""Phase 1 strategy: your range chart preflop, the pot-odds expert postflop. No learning.

This is the baseline the ensemble has to beat.
"""

import random

from .base import Decision, DecisionContext, Strategy, concretize
from .experts import PotOddsExpert, RangeExpert
from .features import compute_features
from .ranges import RangeChart


class RangeOnly(Strategy):
    name = "range"

    def __init__(self, chart: RangeChart, sims: int = 400, rng: random.Random | None = None):
        self.pre = RangeExpert(chart)
        self.post = PotOddsExpert()
        self.sims = sims
        self.rng = rng or random.Random()

    def decide(self, ctx: DecisionContext) -> Decision:
        f = compute_features(ctx, self.sims, self.rng)
        expert = self.pre if self.pre.applies(ctx) else self.post
        dist = expert.advise(ctx, f)
        abstract = self.rng.choices(list(dist), weights=list(dist.values()))[0]
        d = concretize(abstract, ctx)
        d.meta = {"expert": expert.name, "abstract": abstract, "eq": round(f["eq"], 4)}
        return d
