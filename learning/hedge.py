"""Exponential weights (Hedge), the write-up's Section 2.2, kept as a baseline to compare with KT.

Same predict/update interface as KTExperts. eta defaults to the anytime rate sqrt(8 ln N / t).
"""

from __future__ import annotations

import math


class Hedge:
    def __init__(self, names: list[str], prior: dict[str, float] | None = None, eta: float | None = None):
        self.names = list(names)
        prior = prior or {}
        raw = {n: float(prior.get(n, 1.0)) for n in self.names}
        z = sum(raw.values())
        self.prior = {n: v / z for n, v in raw.items()}
        self.eta = eta
        self.t = 0
        self.cum_loss = {n: 0.0 for n in self.names}
        self.cum_mix_loss = 0.0

    def predict(self):
        eta = self.eta or math.sqrt(8 * math.log(max(len(self.names), 2)) / (self.t + 1))
        m = min(self.cum_loss.values())
        raw = {n: self.prior[n] * math.exp(-eta * (self.cum_loss[n] - m)) for n in self.names}
        z = sum(raw.values())
        return {n: v / z for n, v in raw.items()}, {}

    def update(self, w_used, p_used, losses):
        self.cum_mix_loss += sum(p_used[n] * losses[n] for n in self.names)
        for n in self.names:
            self.cum_loss[n] += losses[n]
        self.t += 1

    def regrets(self):
        return {n: self.cum_mix_loss - self.cum_loss[n] for n in self.names}
