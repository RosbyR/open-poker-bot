"""Strategy interface, plus the mapping from abstract actions to legal concrete actions.

Experts speak in ABSTRACT actions so their advice is comparable across spots:
  fold        fold (becomes check when checking is free)
  passive     check if legal, else call
  raise_half  bet/raise about half pot (pot-size formula, see raise_to_for_fraction)
  raise_pot   bet/raise about pot
  all_in      shove
`concretize` turns one into a legal Decision for the current valid_actions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

ABSTRACT = ("fold", "passive", "raise_half", "raise_pot", "all_in")
RAISE_FRACTIONS = {"raise_half": 0.5, "raise_pot": 1.0}


@dataclass
class DecisionContext:
    hand_id: str
    hole_cards: list[str]
    board: list[str]
    street: str
    pot: int
    to_call: int
    my_stack: int
    my_seat: int
    dealer_seat: int
    players: list[dict]
    valid_actions: list[dict]
    history: list[dict] = field(default_factory=list)  # this hand's player_actions (normalised)
    big_blind: int = 20
    my_street_commit: int = 0
    position: str = "?"  # BTN, SB, BB, UTG, HJ, CO
    in_position: bool = False
    preflop_raises: int = 0  # raises (opens count) made so far this hand preflop
    active_opponents: list[dict] = field(default_factory=list)  # [{seat,name,stack,preflop_action}]


@dataclass
class Decision:
    action: Literal["fold", "check", "call", "raise", "all_in"]
    amount: Optional[int] = None
    meta: dict = field(default_factory=dict)

    def key(self) -> tuple:
        return (self.action, self.amount)


class Strategy:
    name = "base"

    def decide(self, ctx: DecisionContext) -> Decision:  # pragma: no cover - interface
        raise NotImplementedError

    def on_hand_end(self, hand: dict) -> None:
        """Called once per finished hand with the hand record (see client.state)."""


# ---------------------------------------------------------------- legality helpers

def va_entry(valid_actions: list[dict], action: str) -> Optional[dict]:
    for v in valid_actions or []:
        if v.get("action") == action:
            return v
    return None


def can(valid_actions, action) -> bool:
    return va_entry(valid_actions, action) is not None


def raise_to_for_fraction(ctx: DecisionContext, frac: float) -> int:
    """Pot-fraction raise expressed as a raise-to total for the street.

    max_bet is the current street bet to match; after calling, the pot is pot + to_call,
    and we raise by `frac` of that. Preflop half-pot from the button gives 2.25bb, pot 3.5bb.
    """
    max_bet = ctx.my_street_commit + ctx.to_call
    return int(round(max_bet + frac * (ctx.pot + ctx.to_call)))


def safe_fallback(valid_actions) -> Decision:
    if can(valid_actions, "check"):
        return Decision("check")
    return Decision("fold")


SHOVE_STUB = 0.5  # a raise leaving less than this share of the resulting pot behind becomes all-in


def concretize(abstract: str, ctx: DecisionContext) -> Decision:
    va = ctx.valid_actions
    if abstract == "fold":
        return Decision("check") if can(va, "check") else Decision("fold")
    if abstract == "passive":
        if can(va, "check"):
            return Decision("check")
        if can(va, "call"):
            return Decision("call")
        if can(va, "all_in"):
            return Decision("all_in")
        return Decision("fold")
    if abstract in RAISE_FRACTIONS:
        r = va_entry(va, "raise")
        if r is None:
            return Decision("all_in") if can(va, "all_in") else concretize("passive", ctx)
        lo, hi = int(r.get("min", 0)), int(r.get("max", 0))
        amt = max(lo, min(hi, raise_to_for_fraction(ctx, RAISE_FRACTIONS[abstract])))
        if amt >= hi and can(va, "all_in"):
            return Decision("all_in")
        # don't leave a stub: if less than half the resulting pot would stay behind, that's an
        # all-in in all but name (live: raised to 1558 with 99 left)
        invest = amt - ctx.my_street_commit
        if ctx.my_stack - invest < SHOVE_STUB * (ctx.pot + invest) and can(va, "all_in"):
            return Decision("all_in")
        return Decision("raise", amt)
    if abstract == "all_in":
        if can(va, "all_in"):
            return Decision("all_in")
        r = va_entry(va, "raise")
        if r is not None:
            return Decision("raise", int(r.get("max")))
        return concretize("passive", ctx)
    raise ValueError(abstract)


def validate(decision: Decision, valid_actions) -> Decision:
    """Force any Decision to be legal. Strategies can never produce an illegal message."""
    va = valid_actions
    a = decision.action
    if a == "raise":
        r = va_entry(va, "raise")
        if r is None:
            return Decision("all_in") if can(va, "all_in") else safe_fallback(va)
        lo, hi = int(r.get("min", 0)), int(r.get("max", 0))
        amt = decision.amount if isinstance(decision.amount, (int, float)) else lo
        amt = int(max(lo, min(hi, int(amt))))
        if amt <= 0:
            return safe_fallback(va)
        return Decision("raise", amt, decision.meta)
    if a == "fold" and can(va, "check"):
        return Decision("check", None, decision.meta)  # folding when checking is free only loses
    if a in ("fold", "check", "call", "all_in") and can(va, a):
        return Decision(a, None, decision.meta)
    if a == "check" and can(va, "call"):
        return safe_fallback(va)  # never auto-call something we didn't choose
    return safe_fallback(va)
