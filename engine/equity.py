"""Monte Carlo equity of a hero hand against opponents.

Each opponent is either a known hand (a tuple of two ints) or a range: a set of
preflop classes, a list of explicit combos (pairs of ints), or None for any two
cards. Ranged hands are drawn by rejection sampling. Returns hero's share of the pot in [0, 1], ties split.
"""

from __future__ import annotations

import random

from .evaluator import evaluate
from .preflop import hand_class


def equity(hero, board, opponents, sims: int = 500, rng: random.Random | None = None) -> float:
    rng = rng or random.Random()
    hero = list(hero)
    board = list(board)
    known = [o for o in opponents if isinstance(o, tuple)]
    dead = set(hero) | set(board)
    for k in known:
        dead |= set(k)
    avail = [c for c in range(52) if c not in dead]
    need_board = 5 - len(board)
    n_unknown = sum(1 for o in opponents if not isinstance(o, tuple))
    if not opponents:
        return 1.0
    if n_unknown == 0 and need_board == 0:
        sims = 1  # fully determined

    total = 0.0
    navail = len(avail)
    for _ in range(sims):
        n = navail

        def draw():
            nonlocal n
            i = rng.randrange(n)
            c = avail[i]
            n -= 1
            avail[i], avail[n] = avail[n], avail[i]
            return c

        opp_hands = []
        for o in opponents:
            if isinstance(o, tuple):
                opp_hands.append(o)
                continue
            if isinstance(o, list):  # explicit combos: pick one whose cards are still in the deck
                live = set(avail[:n])
                cands = [cb for cb in o if cb[0] in live and cb[1] in live]
                if cands:
                    a, b = cands[rng.randrange(len(cands))]
                    for c in (a, b):
                        i = avail.index(c, 0, n)
                        n -= 1
                        avail[i], avail[n] = avail[n], avail[i]
                    opp_hands.append((a, b))
                    continue
                o = None  # every combo is blocked: any two cards
            for _try in range(30):
                a, b = draw(), draw()
                if o is None or hand_class(a, b) in o:
                    break
                n += 2  # put both back (they sit at positions n, n+1)
            else:
                a, b = draw(), draw()  # range too narrow for the dead cards: take anything
            opp_hands.append((a, b))
        full_board = board + [draw() for _ in range(need_board)]
        hs = evaluate(hero + full_board)
        best = hs
        ties = 1
        lost = False
        for oh in opp_hands:
            s = evaluate(list(oh) + full_board)
            if s > best:
                lost = True
                break
            if s == hs:
                ties += 1
        if not lost:
            total += 1.0 / ties
    return total / sims
