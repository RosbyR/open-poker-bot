import random
from pathlib import Path

import pytest

from datasets.phh import abstract_action, replay
from learning.imitation import ImitationPolicy, facing_bucket, keys
from strategy.base import DecisionContext, concretize

HAND = Path("external/phh-pluribus/100/0.phh")


@pytest.mark.skipif(not HAND.exists(), reason="dataset not present")
def test_replay_matches_the_logged_hand():
    ds = list(replay(HAND))
    first = ds[0]
    assert (first["actor"], first["position"], first["pot"], first["to_call"], first["action"]) == \
        ("MrWhite", "UTG", 150, 100, "fold")
    sb_call = next(d for d in ds if d["raw"] == "p1 cc")
    assert sb_call["position"] == "SB" and sb_call["to_call"] == 160 and sb_call["commit"] == 50
    river_bet = next(d for d in ds if d["raw"] == "p1 cbr 230")
    assert river_bet["street"] == "river" and river_bet["pot"] == 520 and river_bet["action"] == "raise_half"
    last = ds[-1]
    assert last["raw"] == "p4 f" and last["to_call"] == 230 and last["in_position"]


def test_abstract_action_inverts_the_bots_own_sizing():
    va = [{"action": "fold"}, {"action": "call", "amount": 100}, {"action": "raise", "min": 200, "max": 10000}]
    ctx = DecisionContext(hand_id="h", hole_cards=["As", "Ad"], board=[], street="preflop", pot=150, to_call=100,
                          my_stack=10000, my_seat=0, dealer_seat=5, players=[], valid_actions=va, position="UTG")
    for a in ("raise_half", "raise_pot"):
        d = concretize(a, ctx)
        assert abstract_action("cbr", d.amount, 0, 100, 150, 10000) == a
    assert abstract_action("cbr", 10000, 0, 100, 150, 10000) == "all_in"
    assert abstract_action("cc", None, 0, 100, 150, 10000) == "passive"


def test_policy_backs_off_to_coarser_keys_and_to_all_players():
    rng = random.Random(0)
    base = {"street": "preflop", "position": "UTG", "in_position": False, "preflop_raises": 0, "board": [],
            "to_call": 100, "pot": 150, "n_opps": 5}
    decisions = [dict(base, actor="Hero", hole=["As", "Ah"], action="raise_half") for _ in range(20)]
    decisions += [dict(base, actor="Other", position="BTN", hole=["2c", "7d"], action="fold") for _ in range(30)]
    pol = ImitationPolicy.build(decisions, "Hero", rng=rng)
    ks = keys("preflop", "UTG", False, 0, ["Ad", "Ac"], [], 100, 150, 5, None)
    assert pol.dist(ks)["raise_half"] > 0.75          # seen often: the data dominates
    unseen = keys("preflop", "CO", False, 0, ["2h", "7s"], [], 100, 150, 5, None)
    d = pol.dist(unseen)                               # Hero never held 72o: everyone else folds it
    assert d["fold"] > d["raise_half"]
    assert abs(sum(d.values()) - 1) < 1e-9


def test_facing_buckets_follow_bet_size():
    assert facing_bucket(0, 100) == "none"
    assert facing_bucket(50, 150) == "small"    # half-pot bet: price 0.25
    assert facing_bucket(100, 200) == "medium"  # pot-size bet: price 0.33
    assert facing_bucket(300, 400) == "large"


def test_imitation_expert_never_folds_when_checking_is_free():
    from strategy.experts import ImitationExpert
    pol = ImitationPolicy({"primary": {}, "all": {}}, "primary", "all")
    va = [{"action": "check"}, {"action": "raise", "min": 20, "max": 1000}]
    ctx = DecisionContext(hand_id="h", hole_cards=["2c", "7d"], board=["Ks", "Qh", "Jd"], street="flop", pot=100,
                          to_call=0, my_stack=1000, my_seat=0, dealer_seat=1, players=[], valid_actions=va,
                          position="BB", active_opponents=[{"seat": 1}])
    d = ImitationExpert(pol, random.Random(1)).advise(ctx, {})
    assert "fold" not in d and abs(sum(d.values()) - 1) < 1e-9


def test_old_logs_closing_action_is_moved_back_to_its_street():
    from tools.fit_profiles import repaired_actions
    rec = {"actions": [
        {"seat": 1, "action": "raise", "street": "preflop"},
        {"seat": 2, "action": "call", "street": "flop"},      # closed preflop
        {"seat": 1, "action": "raise", "street": "flop"},
        {"seat": 2, "action": "fold", "street": "showdown"},  # ended the hand on the flop
    ]}
    assert [a["street"] for a in repaired_actions(rec)] == ["preflop", "preflop", "flop", "flop"]


def test_profile_bot_matches_its_preflop_frequencies():
    from engine.cards import card_str
    from sim.bots import ProfileBot
    prof = {"open": 0.2, "limp": 0.1, "cont_pre": 0.3, "raise_pre": 0.05, "bet_post": 0.3, "fold_post": 0.4,
            "raise_post": 0.1}
    bot = ProfileBot(prof, random.Random(2))
    va = [{"action": "fold"}, {"action": "call", "amount": 20}, {"action": "raise", "min": 40, "max": 2000}]
    rng = random.Random(3)
    acts = []
    for _ in range(3000):
        a, b = rng.sample(range(52), 2)
        ctx = DecisionContext(hand_id="h", hole_cards=[card_str(a), card_str(b)], board=[], street="preflop",
                              pot=30, to_call=20, my_stack=2000, my_seat=0, dealer_seat=1, players=[],
                              valid_actions=va, position="UTG")
        acts.append(bot.decide(ctx).action)
    raise_rate = acts.count("raise") / len(acts)
    call_rate = acts.count("call") / len(acts)
    assert 0.16 < raise_rate < 0.25 and 0.06 < call_rate < 0.15
