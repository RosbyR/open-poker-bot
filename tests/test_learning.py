import math
import random

from learning.ev_model import ValueModel, expert_loss, normalised_losses
from learning.kt_experts import KTExperts
from learning.opponent_model import OpponentModel
from strategy.base import DecisionContext, validate
from strategy.ensemble import EnsembleStrategy
from strategy.experts import default_experts
from strategy.ranges import RangeChart


def test_kt_finds_best_expert_and_regret_is_small():
    rng = random.Random(0)
    names = [f"e{i}" for i in range(6)]
    kt = KTExperts(names)
    for _ in range(4000):
        p, w = kt.predict()
        kt.update(w, p, {n: min(1, max(0, rng.random() * 0.6 + 0.2 - (0.1 if n == "e3" else 0))) for n in names})
    p, _ = kt.predict()
    assert p["e3"] > 0.9
    assert max(kt.regrets().values()) < 2 * math.sqrt(4000 * math.log(6))


def test_kt_wealth_never_negative_adversarial():
    rng = random.Random(1)
    names = ["a", "b", "c"]
    kt = KTExperts(names)
    for t in range(2000):
        p, w = kt.predict()
        # adversary: the currently heaviest expert loses
        top = max(p, key=p.get)
        kt.update(w, p, {n: 1.0 if n == top else rng.random() * 0.2 for n in names})
        assert all(v >= -1e-9 for v in kt.wealth().values())


def test_kt_prior_and_persistence_roundtrip():
    kt = KTExperts(["range", "x"], {"range": 3, "x": 1})
    p, _ = kt.predict()
    assert abs(p["range"] - 0.75) < 1e-9  # before any evidence, play the prior
    kt.update(*kt.predict()[::-1], {"range": 0.0, "x": 1.0})
    d = kt.to_dict()
    kt2 = KTExperts.from_dict(d, ["range", "x", "new"])
    assert kt2.t == 1 and kt2.S["range"] == kt.S["range"] and kt2.S["new"] == 0.0


def test_losses_normalised():
    ol = normalised_losses({"fold": 0.0, "passive": 10.0, "raise_pot": 5.0})
    assert ol == {"fold": 1.0, "passive": 0.0, "raise_pot": 0.5}
    assert expert_loss({"passive": 0.5, "raise_pot": 0.5}, ol) == 0.25


def test_value_model_prefers_value_with_nuts_and_folding_with_air():
    vm = ValueModel(OpponentModel(), sims=400, rng=random.Random(2))
    snap = {"hole": ["As", "Ah"], "board": ["Ad", "Ac", "7h"], "pot": 200, "to_call": 100, "my_commit": 0,
            "my_stack": 1800, "opponents": [{"seat": 1, "name": "v", "stack": 1700, "range_pct": 0.35}]}
    opts = {"fold": {"action": "fold"}, "passive": {"action": "call"}, "raise_pot": {"action": "raise", "amount": 500}}
    v = vm.option_values(snap, opts)
    assert v["passive"] > 0 and v["raise_pot"] > v["fold"]
    snap2 = dict(snap, hole=["2s", "3d"], board=["Ad", "Kc", "Qh", "Jd", "9s"])
    v2 = vm.option_values(snap2, opts, shown={"1": ["Ts", "8c"]})  # villain shows the straight
    assert v2["fold"] == max(v2.values())


def test_ensemble_decides_legally_and_learns(tmp_path):
    chart = RangeChart.load("ranges.toml")
    ens = EnsembleStrategy(default_experts(chart), str(tmp_path / "s.json"), {"range": 3.0},
                           feature_sims=100, value_sims=100, rng=random.Random(3))
    va = [{"action": "fold"}, {"action": "call", "amount": 20}, {"action": "raise", "min": 40, "max": 2000},
          {"action": "all_in", "amount": 2000}]
    ctx = DecisionContext(hand_id="h1", hole_cards=["As", "Ad"], board=[], street="preflop", pot=30, to_call=20,
                          my_stack=2000, my_seat=0, dealer_seat=0, players=[], valid_actions=va, position="BTN",
                          in_position=True, active_opponents=[{"seat": 1, "name": "v", "stack": 1990},
                                                              {"seat": 2, "name": "w", "stack": 1980}])
    d = ens.decide(ctx)
    assert validate(d, va) == d
    assert d.action in ("raise", "all_in")  # AA unopened from the button: everyone raises
    ens.on_hand_end({"hand_id": "h1", "my_seat": 0, "actions": [], "shown_cards": {}})
    ens.save()
    ens2 = EnsembleStrategy(default_experts(chart), str(tmp_path / "s.json"), {"range": 3.0})
    assert "kt:preflop|IP|unopened" in ens2._saved_contexts
    assert ens2._learner("preflop|IP|unopened", [e.name for e in ens2.experts]).t == 1


def test_folding_to_the_big_blind_is_not_folding_to_aggression():
    om = OpponentModel()
    hand = {"actions": [
        # preflop, nobody has raised: a fold here is just not playing the hand
        {"seat": 1, "name": "nit", "action": "fold", "street": "preflop", "facing": True, "facing_aggr": False},
        # preflop facing a raise, and postflop facing a bet: these count
        {"seat": 2, "name": "reg", "action": "fold", "street": "preflop", "facing": True, "facing_aggr": True},
        {"seat": 3, "name": "sta", "action": "call", "street": "flop", "facing": True, "facing_aggr": True},
        # an old log record without facing_aggr: preflop is ignored, postflop counted
        {"seat": 4, "name": "old", "action": "fold", "street": "preflop", "facing": True},
    ]}
    om.observe_hand(hand, my_seat=0)
    assert om.stats["nit"].get("faced", 0) == 0
    assert om.stats["old"].get("faced", 0) == 0
    assert om.stats["reg"]["faced"] == 1 and om.stats["reg"]["folded"] == 1
    assert om.stats["sta"]["faced"] == 1 and om.stats["sta"].get("folded", 0) == 0


def test_equity_against_explicit_combos():
    from engine.cards import parse_cards
    from engine.equity import equity
    hero = parse_cards(["As", "Ah"])
    kk = [tuple(parse_cards(c)) for c in (["Ks", "Kh"], ["Kd", "Kc"])]
    e = equity(hero, [], [kk], sims=3000, rng=random.Random(4))
    assert 0.78 < e < 0.86  # AA vs KK ~ 0.82
    blocked = [tuple(parse_cards(["As", "Kd"]))]  # every combo uses a dead card: falls back to any two
    assert 0.80 < equity(hero, [], [blocked], sims=3000, rng=random.Random(4)) < 0.90


def test_value_model_bluffs_lose_and_big_shoves_are_not_free():
    """The bias seen live: a shove "won" the pot ~85% of the time, so all-in topped every list."""
    vm = ValueModel(OpponentModel(), sims=1500, rng=random.Random(5))
    opts = {"fold": {"action": "fold"}, "passive": {"action": "check"},
            "raise_pot": {"action": "raise", "amount": 200}, "all_in": {"action": "all_in", "amount": 1500}}
    base = {"pot": 200, "to_call": 0, "my_commit": 0, "my_stack": 1500,
            "opponents": [{"seat": 2, "name": "x", "stack": 1500, "range_pct": 0.35}]}
    air = vm.option_values(dict(base, hole=["Qh", "Jd"], board=["Ac", "7s", "2d", "9h"]), opts)
    assert air["passive"] > air["raise_pot"] > air["all_in"]
    assert air["all_in"] < 0
    # an overpair to the board below an ace: a shove only gets called by better
    kk = vm.option_values(dict(base, hole=["Kh", "Kd"], board=["Ac", "7s", "2d", "9h"]), opts)
    assert kk["passive"] > kk["all_in"]


def test_ensemble_learner_updates_with_its_own_weights_not_the_prior_mix(tmp_path):
    chart = RangeChart.load("ranges.toml")
    ens = EnsembleStrategy(default_experts(chart), str(tmp_path / "s.json"), {"range": 3.0},
                           feature_sims=50, value_sims=50, rng=random.Random(6), prior_mix=0.5, autosave=False)
    learner = ens._learner("preflop|IP|unopened", [e.name for e in ens.experts])
    learner.S = {n: (1.0 if n == "aggressor" else -1.0) for n in learner.names}  # p_learn = aggressor only
    learner.t = 1
    va = [{"action": "fold"}, {"action": "call", "amount": 20}, {"action": "raise", "min": 40, "max": 2000}]
    ctx = DecisionContext(hand_id="h2", hole_cards=["7s", "2d"], board=[], street="preflop", pot=30, to_call=20,
                          my_stack=2000, my_seat=0, dealer_seat=0, players=[], valid_actions=va, position="BTN",
                          in_position=True, active_opponents=[{"seat": 1, "name": "v", "stack": 1990}])
    d = ens.decide(ctx)
    assert d.meta["p"]["range"] > 0.1  # the vote includes lambda * pi ...
    rec = ens.pending["h2"][0]
    assert rec["p"]["range"] == 0.0 and abs(rec["p"]["aggressor"] - 1.0) < 1e-9  # ... the update does not


def test_preflop_first_in_equity_counts_one_caller_not_the_whole_table():
    """Live: AQs first-in from the cutoff was folded, with equity 40% against 5 'any two' hands."""
    from strategy.features import compute_features
    va = [{"action": "fold"}, {"action": "call", "amount": 20}, {"action": "raise", "min": 40, "max": 2000}]
    opps = [{"seat": s, "name": str(s), "stack": 2000} for s in (0, 1, 2, 3)]
    def eq(hole, opps=opps):
        ctx = DecisionContext(hand_id="h", hole_cards=hole, board=[], street="preflop", pot=30, to_call=20,
                              my_stack=2000, my_seat=5, dealer_seat=0, players=[], valid_actions=va,
                              position="CO", in_position=False, active_opponents=opps)
        return compute_features(ctx, 1500, random.Random(1))["eq"]
    assert eq(["Ad", "Qs"]) > 0.55 and eq(["7d", "2c"]) < 0.35
    # a player who raised keeps their range, and the players still to act add one caller
    raised = [dict(opps[0], preflop_action="raise")] + opps[1:]
    assert eq(["Ad", "Qs"], raised) < eq(["Ad", "Qs"])


def test_grader_deep_pot_bet_keeps_the_shove_value():
    vm = ValueModel(OpponentModel(), sims=800, rng=random.Random(7))
    opts = {"fold": {"action": "fold"}, "passive": {"action": "check"},
            "raise_pot": {"action": "raise", "amount": 150}, "all_in": {"action": "all_in", "amount": 1900}}
    snap = {"hole": ["9s", "3s"], "board": ["Qd", "9h", "3d"], "pot": 150, "to_call": 0, "my_commit": 0,
            "my_stack": 1900, "street": "flop",
            "opponents": [{"seat": 1, "name": "a", "stack": 1900, "range_pct": 0.15},
                          {"seat": 2, "name": "b", "stack": 1900, "range_pct": 0.35}]}
    v = vm.option_values(snap, opts)
    assert v["raise_pot"] >= v["all_in"]
    air = vm.option_values(dict(snap, hole=["2c", "4h"], board=["Kd", "Jh", "8s"]), opts)
    assert air["all_in"] < 0  # a bluff shove still loses


def test_grader_preflop_open_is_not_credited_with_the_shove():
    # A9o calls a 3x open but folds to a shove, so in hindsight the shove wins the blinds
    # and the open loses. Before, the open was credited with the shove's value.
    vm = ValueModel(OpponentModel(), sims=800, rng=random.Random(7))
    opts = {"fold": {"action": "fold"}, "passive": {"action": "call"},
            "raise_pot": {"action": "raise", "amount": 70}, "all_in": {"action": "all_in", "amount": 2000}}
    opps = [{"seat": s, "name": str(s), "stack": 2000, "range_pct": 1.0} for s in (1, 2, 4, 5)]
    snap = {"hole": ["Kh", "Ts"], "board": [], "pot": 30, "to_call": 20, "my_commit": 0,
            "my_stack": 2000, "street": "preflop", "opponents": opps}
    shown = {1: ["Ah", "9c"], 2: ["7c", "2h"], 4: ["8d", "3s"], 5: ["9h", "4c"]}
    v = vm.option_values(snap, opts, shown)
    assert v["all_in"] > 0 > v["raise_pot"]


def test_grader_shown_hand_calls_only_if_it_would_continue():
    """Live: K7o shoving UTG scored +808 because an opponent later showed 6-4o, as if 6-4o
    would call a 100 bb shove. A known hand calls only from its continuing range."""
    vm = ValueModel(OpponentModel(), sims=600, rng=random.Random(3))
    opts = {"fold": {"action": "fold"}, "passive": {"action": "call", "amount": 20},
            "all_in": {"action": "all_in", "amount": 2000}}
    snap = {"hole": ["Kc", "7h"], "board": [], "pot": 30, "to_call": 20, "my_commit": 0, "my_stack": 2000,
            "street": "preflop", "opponents": [{"seat": 1, "name": "v", "stack": 1990, "range_pct": 1.0}]}
    junk = vm.option_values(snap, opts, shown={1: ["6s", "4h"]})
    assert abs(junk["all_in"] - 30) < 1e-9  # 6-4o folds: we win the blinds, nothing more
    aces = vm.option_values(snap, opts, shown={1: ["Ah", "Ad"]})
    assert aces["all_in"] < -1000  # aces call and we're crushed
    # postflop the same: a missed hand folds to a big bet, a set calls it
    post = {"hole": ["Kc", "Qh"], "board": ["Kd", "8s", "3c"], "pot": 200, "to_call": 0, "my_commit": 0,
            "my_stack": 1800, "street": "flop",
            "opponents": [{"seat": 1, "name": "v", "stack": 1800, "range_pct": 0.35}]}
    popts = {"fold": {"action": "fold"}, "passive": {"action": "check"},
             "all_in": {"action": "all_in", "amount": 1800}}
    assert vm.option_values(post, popts, shown={1: ["7h", "6h"]})["all_in"] == 200
    assert vm.option_values(post, popts, shown={1: ["8h", "8d"]})["all_in"] < -1000


def test_postflop_aggression_narrows_the_opponents_range():
    """Live: equity was always against the preflop range, so top pair called a river raise on a
    board where the flush came in as an '80%' favourite, and 88 called two raises on an ace."""
    from strategy.features import compute_features
    va = [{"action": "fold"}, {"action": "call", "amount": 100}]

    def eq(hole, board, hist):
        ctx = DecisionContext(hand_id="h", hole_cards=hole, board=board, street="river", pot=1480, to_call=816,
                              my_stack=2000, my_seat=0, dealer_seat=3, players=[], valid_actions=va, position="BB",
                              active_opponents=[{"seat": 1, "name": "v", "stack": 2000, "preflop_action": "call"}],
                              history=hist)
        return compute_features(ctx, 2000, random.Random(1))["eq"]
    board = ["5d", "9s", "2s", "As", "4c"]
    raised_twice = [{"seat": 1, "street": "flop", "action": "call"}, {"seat": 1, "street": "turn", "action": "raise"},
                    {"seat": 1, "street": "river", "action": "raise"}]
    assert eq(["8d", "8s"], board, raised_twice) < eq(["8d", "8s"], board, []) - 0.08
    assert eq(["8d", "8s"], board, raised_twice) < 0.36  # below the price: fold
    # the nuts (K-high spade flush with the As on board) doesn't care
    assert eq(["Ks", "Qs"], board, raised_twice) > 0.9


def test_warmup_votes_by_the_prior_until_a_context_has_data(tmp_path):
    chart = RangeChart.load("ranges.toml")
    ens = EnsembleStrategy(default_experts(chart, policy=None), str(tmp_path / "s.json"), {"range": 3.0},
                           feature_sims=50, value_sims=50, rng=random.Random(6), prior_mix=0.3, warmup=50,
                           autosave=False)
    learner = ens._learner("preflop|IP|unopened", [e.name for e in ens.experts])
    learner.S = {n: (1.0 if n == "aggressor" else -1.0) for n in learner.names}  # KT: aggressor only
    va = [{"action": "fold"}, {"action": "call", "amount": 20}, {"action": "raise", "min": 40, "max": 2000}]
    ctx = DecisionContext(hand_id="h3", hole_cards=["7s", "2d"], board=[], street="preflop", pot=30, to_call=20,
                          my_stack=2000, my_seat=0, dealer_seat=0, players=[], valid_actions=va, position="BTN",
                          in_position=True, active_opponents=[{"seat": 1, "name": "v", "stack": 1990}])
    learner.t = 2   # two updates: still ~96% prior
    assert ens.decide(ctx).meta["p"]["aggressor"] < 0.2
    learner.t = 500  # long after warm-up: lambda back to 0.3
    assert abs(ens.decide(ctx).meta["p"]["aggressor"] - (0.7 + 0.3 * learner.prior["aggressor"])) < 1e-3


def test_equity_experts_open_or_fold_but_never_limp(tmp_path):
    """Live: the aggressor (69% of the vote) limped Q9o from the HJ and 7-2o from the SB."""
    from strategy.experts import AggressorExpert, PotOddsExpert, no_open_limp
    from strategy.features import compute_features
    va = [{"action": "fold"}, {"action": "call", "amount": 20}, {"action": "raise", "min": 40, "max": 2000}]
    opps = [{"seat": s, "name": str(s), "stack": 2000} for s in (0, 1, 2, 3)]
    def ctx(pos, hole):
        return DecisionContext(hand_id="h", hole_cards=hole, board=[], street="preflop", pot=30, to_call=20,
                               my_stack=2000, my_seat=5, dealer_seat=0, players=[], valid_actions=va, position=pos,
                               in_position=False, active_opponents=opps)
    c = ctx("HJ", ["9s", "Qh"])
    f = compute_features(c, 500, random.Random(1))
    for e in (AggressorExpert(), PotOddsExpert()):
        d = no_open_limp(e.advise(c, f), c)
        assert "passive" not in d and abs(sum(d.values()) - 1) < 1e-9
    assert no_open_limp({"passive": 0.8, "fold": 0.2}, c) == {"raise_half": 0.8, "fold": 0.2}
    sb = ctx("SB", ["7s", "2d"])  # the small blind no longer completes either: 7-2o folds,
    assert no_open_limp({"passive": 1.0}, sb, {"eq": 0.33}) == {"fold": 1.0}
    assert no_open_limp({"passive": 1.0}, sb, {"eq": 0.45}) == {"raise_half": 1.0}  # a real hand opens
    bb_free = DecisionContext(**{**c.__dict__, "position": "BB", "to_call": 0})  # a free check stays a check
    assert no_open_limp({"passive": 1.0}, bb_free) == {"passive": 1.0}
    # facing a raise, out of position needs more equity than the raw price
    raised = DecisionContext(**{**c.__dict__, "preflop_raises": 1, "to_call": 28, "pot": 154})
    assert compute_features(raised, 100, random.Random(1))["pot_odds"] > 28 / (154 + 28)


def test_raises_over_a_bet_narrow_harder_than_bets():
    """Live 2026-12-13: K7s (top pair, weak kicker) saw '34% equity' against a flop check-raise
    followed by a turn shove, called 2,220 and lost to a set. A raise over a bet keeps far less
    of the range (and few bluffs) than a small bet first in."""
    from learning.ev_model import postflop_bluff_share, postflop_keep
    small_bet = [{"seat": 1, "street": "flop", "action": "raise", "delta": 40, "facing_aggr": False}]
    pot_bet = [{"seat": 1, "street": "flop", "action": "raise", "delta": 30, "facing_aggr": False}]
    # pot is START_POT=30 with nothing else in: a 30-chip bet is pot-size, 15 is half
    assert postflop_keep([dict(small_bet[0], delta=15)], 1) > postflop_keep(pot_bet, 1) > postflop_keep(
        [dict(pot_bet[0], delta=90)], 1)
    check_raise_shove = [
        {"seat": 0, "street": "flop", "action": "raise", "delta": 71, "facing_aggr": False},
        {"seat": 1, "street": "flop", "action": "raise", "delta": 298, "facing_aggr": True},
        {"seat": 0, "street": "turn", "action": "raise", "delta": 518, "facing_aggr": False},
        {"seat": 1, "street": "turn", "action": "all_in", "delta": 2220, "facing_aggr": True},
    ]
    assert postflop_keep(check_raise_shove, 1) <= 0.35 * 0.25 + 1e-9
    assert postflop_bluff_share(check_raise_shove, 1) < postflop_bluff_share(small_bet, 1)


def test_range_expert_calls_a_shove_only_with_the_allin_range():
    """Live 2026-12-13: a 300 bb shove counted as 'facing one raise', where the flat-call list
    starts JJ-22. Facing a raise that commits us, only [call_allin] calls."""
    from strategy.experts import RangeExpert
    from strategy.ranges import RangeChart
    exp = RangeExpert(RangeChart.load("ranges.toml"))
    va = [{"action": "fold"}, {"action": "call", "amount": 1980}]

    def advice(cls, to_call):
        ctx = DecisionContext(hand_id="h", hole_cards=["2s", "2d"], board=[], street="preflop", pot=2010,
                              to_call=to_call, my_stack=2000, my_seat=0, dealer_seat=1, players=[], valid_actions=va,
                              position="BB", preflop_raises=1, active_opponents=[{"seat": 1, "name": "v", "stack": 0}])
        return exp.advise(ctx, {"hand_class": cls, "spr": 0.5})
    assert advice("22", 1980) == {"fold": 1.0}
    assert advice("JJ", 1980) == {"passive": 1.0}
    assert advice("AA", 1980) == {"all_in": 1.0}
    assert advice("22", 40) == {"passive": 1.0}  # a normal open: the BB still defends 22
