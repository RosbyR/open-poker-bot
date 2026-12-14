"""Replay Poker Hand History (PHH) files into decision points.

PHH (https://phh.readthedocs.io) is TOML. For no-limit hold'em ('NT'):
  blinds_or_straddles = [50, 100, 0, 0, 0, 0]   p1 posts the small blind, p2 the big blind
  starting_stacks     = [...]
  actions = ['d dh p1 TcQc', ...   deal hole cards
             'p3 f', 'p4 cbr 210', 'p1 cc',  fold / check-call / bet-raise TO 210 (street total)
             'd db 7d5h9d', ...    deal board cards
             'p1 sm TcQc']         show at showdown
Seats p1..pN are in postflop order: p1 = SB, p2 = BB, ..., pN = button.

Each decision point carries the same quantities the live bot sees in a DecisionContext (pot
including current-street bets, to_call, commit, stack, position, in_position, preflop raise
count), plus the actor's hole cards and the action, mapped to the bot's abstract actions.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Iterator

from strategy.positions import seat_positions

STREETS = ("preflop", "flop", "turn", "river")


def abstract_action(op: str, raise_to: int | None, commit: int, to_call: int, pot: int, stack: int) -> str:
    """Map an observed action to fold / passive / raise_half / raise_pot / all_in, using the same
    pot-size formula the bot uses to turn abstract raises into amounts:
        raise_to = (commit + to_call) + f * (pot + to_call),  f = 0.5 or 1.0"""
    if op == "f":
        return "fold"
    if op == "cc":
        return "passive"
    if raise_to is None:
        return "raise_half"
    if raise_to >= commit + stack:  # everything in
        return "all_in"
    f = (raise_to - (commit + to_call)) / max(pot + to_call, 1)
    return "raise_half" if f < 0.75 else "raise_pot"


def _positions(n: int) -> dict[int, str]:
    # p1..pn in postflop order, the button is the last seat; reuse the bot's own naming
    seats = list(range(n))
    return seat_positions(seats, n - 1)


def replay(path: str | Path) -> Iterator[dict]:
    d = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("variant") != "NT":
        return
    players = d["players"]
    n = len(players)
    stacks = list(d["starting_stacks"])
    blinds = list(d["blinds_or_straddles"])
    bb = max(blinds) or 1
    commit = [0] * n
    for i, b in enumerate(blinds):
        commit[i] = min(b, stacks[i])
        stacks[i] -= commit[i]
    pot = sum(commit)
    folded = [False] * n
    hole: dict[int, list[str]] = {}
    board: list[str] = []
    street = 0
    preflop_raises = 0
    pos = _positions(n)
    hand_id = f"{Path(path).parent.name}/{Path(path).stem}"

    for a in d["actions"]:
        parts = a.split()
        if parts[0] == "d":
            if parts[1] == "dh":
                cards = parts[3]
                hole[int(parts[2][1:]) - 1] = [cards[i:i + 2] for i in range(0, len(cards), 2)]
            elif parts[1] == "db":
                cards = parts[2]
                board += [cards[i:i + 2] for i in range(0, len(cards), 2)]
                street += 1
                commit = [0] * n
            continue
        i = int(parts[0][1:]) - 1
        op = parts[1]
        if op == "sm":
            continue
        to_call = max(0, min(max(commit) - commit[i], stacks[i]))
        active = [j for j in range(n) if not folded[j]]
        raise_to = int(parts[2]) if op == "cbr" and len(parts) > 2 else None
        yield {
            "hand_id": hand_id, "actor": players[i], "seat": i, "position": pos[i],
            "street": STREETS[min(street, 3)], "hole": hole.get(i, []), "board": list(board),
            "pot": pot, "to_call": to_call, "commit": commit[i], "stack": stacks[i], "big_blind": bb,
            "in_position": i == max(active), "n_opps": len(active) - 1,
            "preflop_raises": preflop_raises,
            "action": abstract_action(op, raise_to, commit[i], to_call, pot, stacks[i]),
            "raw": a,
        }
        if op == "f":
            folded[i] = True
        elif op == "cc":
            pay = to_call
            commit[i] += pay
            stacks[i] -= pay
            pot += pay
        elif op == "cbr":
            pay = min(raise_to - commit[i], stacks[i])
            commit[i] += pay
            stacks[i] -= pay
            pot += pay
            if street == 0:
                preflop_raises += 1


def iter_dataset(root: str | Path) -> Iterator[dict]:
    for p in sorted(Path(root).rglob("*.phh")):
        yield from replay(p)
