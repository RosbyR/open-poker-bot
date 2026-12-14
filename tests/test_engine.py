import itertools
import random

from engine.cards import parse_cards
from engine.equity import equity
from engine.evaluator import category, evaluate
from engine.preflop import combos, hand_class, parse_range, top_percent
from sim.engine import HandEngine


def test_evaluator_matches_best_five_of_seven():
    rng = random.Random(0)
    for _ in range(1500):
        c = rng.sample(range(52), 7)
        assert evaluate(c) == max(evaluate(list(x)) for x in itertools.combinations(c, 5))


def test_evaluator_categories_and_order():
    E = lambda xs: evaluate(parse_cards(xs))
    assert category(E(["As", "Ks", "Qs", "Js", "Ts", "2d", "3c"])) == "straight flush"
    assert category(E(["As", "2d", "3c", "4h", "5s", "Kd", "Kh"])) == "straight"  # wheel beats a pair
    assert E(["As", "Ad", "Kc", "Kd", "2s"]) > E(["As", "Ad", "Qc", "Qd", "Ks"])
    assert E(["2s", "3s", "4s", "5s", "6s"]) > E(["As", "2d", "3c", "4h", "5s"])
    assert E(["Ah", "Kh", "Qh", "Jh", "9h"]) > E(["Ts", "Js", "Qd", "Kc", "Ad"])


def test_equity_sanity():
    rng = random.Random(1)
    aa = parse_cards(["As", "Ah"])
    assert 0.80 < equity(aa, [], [None], 3000, rng) < 0.89
    # known vs known on a complete board is exact
    board = parse_cards(["2c", "7d", "9h", "Jc", "Ks"])
    assert equity(aa, board, [tuple(parse_cards(["Ts", "8c"]))], 10, rng) == 0.0  # straight
    assert equity(aa, board, [tuple(parse_cards(["Ad", "Ac"]))], 10, rng) == 0.5


def test_ranges():
    assert parse_range("22+") == frozenset(r * 2 for r in "23456789TJQKA")
    assert parse_range("ATs+") == {"ATs", "AJs", "AQs", "AKs"}
    assert parse_range("A2s-A4s, KQ") == {"A2s", "A3s", "A4s", "KQs", "KQo"}
    assert hand_class(*parse_cards(["Kd", "As"])) == "AKo"
    assert "AA" in top_percent(0.01) and "72o" not in top_percent(0.5)
    assert sum(combos(c) for c in top_percent(1.0)) == 1326


def test_engine_conserves_chips_and_terminates():
    rng = random.Random(5)
    for h in range(300):
        stacks = [(s, f"p{s}", rng.choice([40, 300, 2000, 5000])) for s in range(rng.randint(2, 6))]
        eng = HandEngine(stacks, dealer=h % len(stacks), rng=rng)
        total = sum(st for _, _, st in stacks)
        steps = 0
        while not eng.finished:
            seat = eng.to_act
            va = eng.valid_actions(seat)
            v = rng.choice(va)
            amt = rng.randint(v["min"], v["max"]) if v["action"] == "raise" else None
            eng.act(seat, v["action"], amt)
            steps += 1
            assert steps < 200
        assert sum(s.stack for s in eng.seats.values()) == total
