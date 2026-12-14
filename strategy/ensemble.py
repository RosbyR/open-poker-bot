"""The expert vote. One coin-betting learner per context decides how much each expert's vote counts.

decide():
  1. features (equity etc.) computed once and shared
  2. learner = learners[context_key(ctx)]; (p, w) = learner.predict()
  3. each applicable expert gives a distribution over abstract actions; each abstract action is
     mapped to a concrete legal action, so experts that mean the same thing pool their votes
  4. vote(action) = sum_i p_i * expert_i(action)
     mode "vote":   deterministic weighted vote (the default), in two stages: first
                    fold vs check/call vs bet/raise, then the most-voted size in that group
     mode "sample": sample from the vote (the mixture that the regret bound is stated for)
  5. remember (p, w, expert distributions, snapshot) until the hand ends

on_hand_end():
  opponent model absorbs the hand, then each remembered decision is scored by the value model
  with hindsight (shown cards), expert losses go to that context's learner, and state is saved.
"""

from __future__ import annotations

import logging
import random
import threading
from collections import OrderedDict

from learning.contexts import context_key
from learning.ev_model import ValueModel, expert_loss, modal_loss, normalised_losses
from learning.hedge import Hedge
from learning.kt_experts import KTExperts
from learning.opponent_model import OpponentModel
from learning.store import load_state, save_state

from .base import ABSTRACT, Decision, DecisionContext, Strategy, concretize
from .experts import OWN_PREFLOP, Expert, no_open_limp
from .features import compute_features

log = logging.getLogger(__name__)


class EnsembleStrategy(Strategy):
    name = "ensemble"

    def __init__(
        self,
        experts: list[Expert],
        state_path: str,
        prior: dict[str, float] | None = None,
        mode: str = "vote",
        learner: str = "kt",
        feature_sims: int = 400,
        value_sims: int = 300,
        rng: random.Random | None = None,
        autosave: bool = True,
        prior_mix: float = 0.0,
        warmup: int = 50,
        loss: str = "mode",
    ):
        assert mode in ("vote", "sample")
        assert loss in ("mode", "mixed")
        self.loss_fn = modal_loss if loss == "mode" else expert_loss
        assert learner in ("kt", "hedge")
        self.experts = experts
        self.state_path = state_path
        self.prior = prior or {}
        self.mode = mode
        self.learner_kind = learner
        self.feature_sims = feature_sims
        self.rng = rng or random.Random()
        self.autosave = autosave
        self.prior_mix = prior_mix  # lambda in p' = (1-lambda) p + lambda pi  (DECISIONS.md section 3)
        # warm-up: lambda_t = max(prior_mix, 1 - t / warmup), so a context votes by the prior
        # until it has data; live, KT gave one expert ~70% of a context's vote after 2-3 updates
        self.warmup = warmup
        self.lock = threading.Lock()
        state = load_state(state_path)
        self._saved_contexts: dict = state.get("contexts", {})
        self.learners: dict[str, KTExperts | Hedge] = {}
        self.opp_model = OpponentModel()
        self.opp_model.load(state.get("opponents", {}))
        self.value_model = ValueModel(self.opp_model, sims=value_sims, rng=self.rng)
        self.pending: OrderedDict[str, list[dict]] = OrderedDict()

    # ---------------------------------------------------------------- learners
    def _learner(self, key: str, names: list[str]):
        lk = f"{self.learner_kind}:{key}"
        cur = self.learners.get(lk)
        if cur is not None and cur.names == names:
            return cur
        prior = {n: self.prior.get(n, 1.0) for n in names}
        if self.learner_kind == "kt":
            saved = (cur.to_dict() if cur is not None else None) or self._saved_contexts.get(lk)
            obj = KTExperts.from_dict(saved, names, prior) if saved else KTExperts(names, prior)
        else:
            obj = Hedge(names, prior)
        self.learners[lk] = obj
        return obj

    # ---------------------------------------------------------------- deciding
    @staticmethod
    def options(ctx: DecisionContext) -> dict[str, dict]:
        out = {}
        for a in ABSTRACT:
            d = concretize(a, ctx)
            out[a] = {"action": d.action, "amount": d.amount}
        return out

    @staticmethod
    def snapshot(ctx: DecisionContext, f: dict) -> dict:
        return {
            "hole": list(ctx.hole_cards), "board": list(ctx.board), "pot": ctx.pot,
            "to_call": ctx.to_call, "my_commit": ctx.my_street_commit, "my_stack": ctx.my_stack,
            "opponents": f["opponents"], "street": ctx.street,
        }

    def decide(self, ctx: DecisionContext) -> Decision:
        f = compute_features(ctx, self.feature_sims, self.rng)
        experts = [e for e in self.experts if e.applies(ctx)]
        names = [e.name for e in experts]
        key = context_key(ctx)
        with self.lock:
            learner = self._learner(key, names)
            p_learn, w = learner.predict()
        # vote with p' = (1 - lambda) p + lambda pi, but update the learner with its own p:
        # the KT reduction's guarantee needs <g, p_learn> <= 0 for the p it computed itself
        p = p_learn
        lam = self.prior_mix
        if self.warmup > 0:
            lam = max(lam, 1.0 - learner.t / self.warmup)
        if lam > 0:
            p = {n: (1 - lam) * p_learn[n] + lam * learner.prior[n] for n in p_learn}
        dists: dict[str, dict[str, float]] = {}
        for e in experts:
            try:
                d = e.advise(ctx, f)
                dists[e.name] = d if e.name in OWN_PREFLOP else no_open_limp(d, ctx, f)
            except Exception:  # a broken expert must not break the bot
                log.exception("expert %s failed", e.name)
                dists[e.name] = {"passive": 1.0}
        options = self.options(ctx)
        votes: dict[tuple, float] = {}
        for n, dist in dists.items():
            for a, prob in dist.items():
                o = options[a]
                k = (o["action"], o["amount"])
                votes[k] = votes.get(k, 0.0) + p.get(n, 0.0) * prob
        if self.mode == "sample":
            keys = list(votes)
            choice = self.rng.choices(keys, weights=[votes[k] for k in keys])[0]
        else:
            # two-stage vote, so raise sizes don't split the raise vote:
            # 1) fold vs check/call vs bet/raise   2) the most-voted size within the winner
            groups: dict[str, float] = {}
            for k, v in votes.items():
                groups[_group(k[0])] = groups.get(_group(k[0]), 0.0) + v
            g = max(groups, key=lambda x: (groups[x], -_GROUP_ORDER[x]))
            choice = max((k for k in votes if _group(k[0]) == g), key=lambda k: (votes[k], -_aggr(k[0])))
        record = {
            "hand_id": ctx.hand_id, "context": key, "p": p_learn, "w": w, "dists": dists,
            "options": options, "snap": self.snapshot(ctx, f), "chosen": list(choice),
        }
        with self.lock:
            self.pending.setdefault(ctx.hand_id, []).append(record)
            while len(self.pending) > 50:  # hands that never got a result
                self.pending.popitem(last=False)
        meta = {
            "context": key,
            "p": {n: round(v, 4) for n, v in p.items()},
            "votes": {f"{k[0]}:{k[1]}": round(v, 4) for k, v in votes.items()},
            "eq": round(f["eq"], 4), "strength": round(f["strength"], 4), "pot_odds": round(f["pot_odds"], 4),
        }
        return Decision(choice[0], choice[1], meta)

    # ---------------------------------------------------------------- learning
    def on_hand_end(self, hand: dict) -> None:
        with self.lock:
            records = self.pending.pop(hand.get("hand_id"), [])
        self.opp_model.observe_hand(hand, hand.get("my_seat"))
        shown = hand.get("shown_cards") or {}
        summaries = []
        for r in records:
            try:
                vals = self.value_model.option_values(r["snap"], r["options"], shown)
            except Exception:
                log.exception("value model failed; skipping update")
                continue
            ol = normalised_losses(vals)
            losses = {n: self.loss_fn(d, ol) for n, d in r["dists"].items()}
            with self.lock:
                learner = self._learner(r["context"], list(r["dists"]))
                learner.update(r["w"], r["p"], losses)
            summaries.append({
                "context": r["context"], "chosen": r["chosen"],
                "values": {k: round(v, 2) for k, v in vals.items()},
                "losses": {k: round(v, 4) for k, v in losses.items()},
            })
        hand["learning"] = summaries
        if self.autosave and records:
            self.save()

    def save(self) -> None:
        with self.lock:
            ctxs = dict(self._saved_contexts)
            for lk, obj in self.learners.items():
                if isinstance(obj, KTExperts):
                    ctxs[lk] = obj.to_dict()
            self._saved_contexts = ctxs
            state = {"version": 1, "contexts": ctxs, "opponents": self.opp_model.to_dict()}
        save_state(self.state_path, state)

    def report(self) -> str:
        """Human-readable table: weights, Skeptic's wealth per expert, regret per context."""
        lines = []
        for lk, obj in sorted(self.learners.items()):
            if not isinstance(obj, KTExperts):
                continue
            p, _ = obj.predict()
            wealth = obj.wealth()
            reg = obj.regrets()
            lines.append(f"{lk}  (T={obj.t}, bound~{obj.regret_bound():.1f})")
            for n in obj.names:
                lines.append(f"   {n:10s} p={p[n]:.3f}  wealth={wealth[n]:9.3f}  regret_vs={reg[n]:8.2f}")
        return "\n".join(lines)


def _aggr(action: str) -> int:
    return {"fold": 0, "check": 1, "call": 2, "raise": 3, "all_in": 4}.get(action, 5)


_GROUP_ORDER = {"fold": 0, "passive": 1, "aggressive": 2}


def _group(action: str) -> str:
    if action == "fold":
        return "fold"
    if action in ("check", "call"):
        return "passive"
    return "aggressive"
