"""Parameter-free learning with expert advice by coin betting.

Orabona & Pál (2016), "Coin Betting and Parameter-Free Online Learning", Algorithm 2
(LEA from the KT potential). Each expert i runs its own Krichevsky-Trofimov bettor on the
"coin" g~_{t,i} = the instantaneous regret against expert i:

    Wealth_{t-1,i} = 1 + sum_{s<t} g~_{s,i} * w_{s,i}           (Skeptic's capital on expert i)
    beta_{t,i}     = (sum_{s<t} g~_{s,i}) / t                    (KT betting fraction)
    w_{t,i}        = beta_{t,i} * Wealth_{t-1,i}                 (the bet)
    p^_{t,i}       = pi_i * max(w_{t,i}, 0)
    p_t            = p^_t / ||p^_t||_1    (or the prior pi if every bet is <= 0)

  after the loss vector l_t in [0,1]^N is revealed:
    g_{t,i}  = <l_t, p_t> - l_{t,i}                              (how much better expert i did)
    g~_{t,i} = g_{t,i}           if w_{t,i} > 0
             = max(g_{t,i}, 0)   otherwise

There is no learning rate. Regret against any mixture u is O(sqrt(T * (1 + KL(u || pi))))
up to log factors, and it holds at every T (anytime), so no doubling trick is needed.
The prior pi is where "the range is a suggestion" lives: a larger pi_i means more trust up front.

Delayed feedback: poker losses arrive at hand end, so `predict` returns the bets it used and
`update` takes them back. Several predictions can share one state before their updates land.

The GTP connection: 1 + G_i is exactly Skeptic's capital in the game "the forecaster's regret
against expert i is bounded". If any expert's wealth explodes, that expert is beating the vote.
"""

from __future__ import annotations

import math


class KTExperts:
    def __init__(self, names: list[str], prior: dict[str, float] | None = None):
        self.names = list(names)
        prior = prior or {}
        raw = {n: float(prior.get(n, 1.0)) for n in self.names}
        z = sum(raw.values())
        self.prior = {n: v / z for n, v in raw.items()}
        self.t = 0  # completed rounds
        self.S = {n: 0.0 for n in self.names}  # sum of g~
        self.G = {n: 0.0 for n in self.names}  # sum of g~ * w   (wealth - 1)
        self.cum_loss = {n: 0.0 for n in self.names}
        self.cum_mix_loss = 0.0

    # ------------------------------------------------------------------ core
    def bets(self) -> dict[str, float]:
        denom = self.t + 1
        return {n: (self.S[n] / denom) * (1.0 + self.G[n]) for n in self.names}

    def predict(self) -> tuple[dict[str, float], dict[str, float]]:
        """Returns (p, w): mixture weights over experts and the KT bets used to make them."""
        w = self.bets()
        phat = {n: self.prior[n] * max(w[n], 0.0) for n in self.names}
        z = sum(phat.values())
        if z <= 0.0:
            return dict(self.prior), w
        return {n: v / z for n, v in phat.items()}, w

    def update(self, w_used: dict[str, float], p_used: dict[str, float], losses: dict[str, float]) -> None:
        mix = sum(p_used.get(n, 0.0) * losses[n] for n in self.names)
        for n in self.names:
            g = mix - losses[n]
            gt = g if w_used.get(n, 0.0) > 0.0 else max(g, 0.0)
            self.S[n] += gt
            self.G[n] += gt * w_used.get(n, 0.0)
            self.cum_loss[n] += losses[n]
        self.cum_mix_loss += mix
        self.t += 1

    # ------------------------------------------------------------ diagnostics
    def wealth(self) -> dict[str, float]:
        """Skeptic's capital on each expert (starts at 1; it can never go below 0)."""
        return {n: 1.0 + self.G[n] for n in self.names}

    def regrets(self) -> dict[str, float]:
        """Cumulative regret of the mixture against each expert (positive = expert did better)."""
        return {n: self.cum_mix_loss - self.cum_loss[n] for n in self.names}

    def regret_bound(self) -> float:
        """Rough anytime yardstick sqrt(T * (ln N + ln(1+T))): regrets far above it mean a bug."""
        T = max(self.t, 1)
        return math.sqrt(T * (math.log(len(self.names)) + math.log(1 + T)))

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {
            "names": self.names, "prior": self.prior, "t": self.t, "S": self.S, "G": self.G,
            "cum_loss": self.cum_loss, "cum_mix_loss": self.cum_mix_loss,
        }

    @classmethod
    def from_dict(cls, d: dict, names: list[str] | None = None, prior: dict[str, float] | None = None) -> "KTExperts":
        """Restore; experts added since the save start fresh, and removed ones are dropped."""
        names = names or d["names"]
        obj = cls(names, prior if prior is not None else d.get("prior"))
        obj.t = int(d.get("t", 0))
        for n in names:
            obj.S[n] = float(d.get("S", {}).get(n, 0.0))
            obj.G[n] = float(d.get("G", {}).get(n, 0.0))
            obj.cum_loss[n] = float(d.get("cum_loss", {}).get(n, 0.0))
        obj.cum_mix_loss = float(d.get("cum_mix_loss", 0.0))
        return obj
