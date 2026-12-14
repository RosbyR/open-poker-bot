"""Features computed once per decision and shared by all experts."""

from __future__ import annotations

import random

from engine.cards import parse_cards
from engine.equity import equity
from engine.preflop import hand_class
from learning.ev_model import (CALL_PCT, narrowed_range, postflop_bluff_share, postflop_keep, preflop_range_pct,
                               range_spec)

from .base import DecisionContext

REALIZE_IP, REALIZE_OOP = 0.85, 0.7  # share of raw preflop equity a call realizes


def opponent_snapshot(ctx: DecisionContext) -> list[dict]:
    return [
        {
            "seat": o["seat"], "name": o.get("name"), "stack": o.get("stack", 0),
            "range_pct": preflop_range_pct(o.get("preflop_action")),
            "keep": postflop_keep(ctx.history, o["seat"]),
            "bluff": postflop_bluff_share(ctx.history, o["seat"]),
        }
        for o in ctx.active_opponents
    ]


def equity_field(ctx: DecisionContext, opps: list[dict]) -> list:
    """Who we expect to play against. Postflop: every active opponent. Preflop: the players who
    put money in voluntarily, with their implied ranges, plus ONE representative caller (top 35%)
    for everybody still to act. Counting each player behind as calling with any two cards made
    AQs look like a 36% hand first-in from the cutoff, so the equity experts folded it."""
    if ctx.street != "preflop":
        board = parse_cards(ctx.board)
        dead = set(parse_cards(ctx.hole_cards)) | set(board)
        return [narrowed_range(o["range_pct"], o["keep"], board, dead, o["bluff"]) for o in opps] or [None]
    entered = [o for o in opps if o["range_pct"] < 0.999]
    specs = [range_spec(o["range_pct"]) for o in entered]
    if len(entered) < len(opps):
        specs.append(range_spec(CALL_PCT))
    return specs or [None]


def compute_features(ctx: DecisionContext, sims: int = 400, rng: random.Random | None = None) -> dict:
    rng = rng or random.Random()
    hero = parse_cards(ctx.hole_cards)
    board = parse_cards(ctx.board)
    opps = opponent_snapshot(ctx)
    specs = equity_field(ctx, opps)
    eq = equity(hero, board, specs, sims, rng)
    tightest = min(opps, key=lambda o: o["range_pct"] * o["keep"]) if opps else None
    t_spec = (narrowed_range(tightest["range_pct"], tightest["keep"], board, set(hero) | set(board), tightest["bluff"])
              if tightest and ctx.street != "preflop" else range_spec(tightest["range_pct"]) if tightest else None)
    strength = equity(hero, board, [t_spec], sims, rng)
    pot_odds = ctx.to_call / (ctx.pot + ctx.to_call) if ctx.to_call > 0 else 0.0
    if ctx.street == "preflop" and ctx.preflop_raises > 0 and pot_odds > 0:
        # a preflop call doesn't win its raw equity: it has to be played through three streets,
        # worse out of position. Compare equity with price / realization (live: Q9o called a
        # raise out of position 4-way at "18% equity vs a 15% price").
        pot_odds = min(1.0, pot_odds / (REALIZE_IP if ctx.in_position else REALIZE_OOP))
    return {
        "eq": eq,                # share of the pot against the expected field (equity_field)
        "strength": strength,    # heads-up equity against the tightest active opponent
        "pot_odds": pot_odds,    # equity needed to call (preflop vs a raise: / realization)
        "spr": ctx.my_stack / max(ctx.pot, 1),
        "n_opps": len(specs) if opps else 0,
        "facing": ctx.to_call > 0,
        "hand_class": hand_class(hero[0], hero[1]) if len(hero) == 2 else "",
        "opponents": opps,
    }
