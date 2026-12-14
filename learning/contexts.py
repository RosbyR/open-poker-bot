"""Context key: one independent KT learner per key ("separate weights per context").

  preflop:   position (IP/OOP postflop-to-be) x unopened / vs_raise / vs_3bet   -> 6 learners
  postflop:  street x IP/OOP x unopened / facing (a bet to call)                 -> 12 learners

Preflop uses the raise count, not to_call, because the big blind alone makes every first-in
spot "facing" 20 chips. Learners are created on first use and saved by key, so changing the
scheme just starts fresh learners beside the old ones.
"""

from strategy.base import DecisionContext


def context_key(ctx: DecisionContext) -> str:
    pos = "IP" if ctx.in_position else "OOP"
    if ctx.street == "preflop":
        sit = "unopened" if ctx.preflop_raises <= 0 else "vs_raise" if ctx.preflop_raises == 1 else "vs_3bet"
        return f"preflop|{pos}|{sit}"
    facing = "facing" if ctx.to_call > 0 else "unopened"
    return f"{ctx.street}|{pos}|{facing}"
