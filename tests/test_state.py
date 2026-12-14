from client.state import TableState, build_context
from strategy.positions import is_in_position, seat_positions


def table():
    ts = TableState()
    ts.on_table_joined({"table_id": "t1", "seat": 2, "players": [
        {"seat": 0, "name": "a", "stack": 2000}, {"seat": 1, "name": "b", "stack": 2000},
        {"seat": 2, "name": "me", "stack": 2000}, {"seat": 4, "name": "c", "stack": 2000}]})
    return ts


def test_blinds_positions_and_commits():
    ts = table()
    ts.on_hand_start({"hand_id": "h1", "seat": 2, "dealer_seat": 0, "blinds": {"small_blind": 10, "big_blind": 20}})
    h = ts.hand
    assert h.commits == {1: 10, 2: 20}  # seat 1 SB, seat 2 (me) BB
    assert seat_positions(h.seats_in_hand, 0) == {0: "BTN", 1: "SB", 2: "BB", 4: "CO"}
    # CO raises to 60 (no contribution_delta: derived from the stack)
    ts.on_player_action({"seat": 4, "name": "c", "action": "raise", "amount": 60, "street": "preflop", "stack": 1940, "pot": 90})
    ts.on_player_action({"seat": 0, "name": "a", "action": "fold", "street": "preflop", "stack": 2000, "pot": 90})
    ts.on_player_action({"seat": 1, "name": "b", "action": "call", "amount": 60, "street": "preflop", "stack": 1940, "pot": 140})
    assert h.preflop_raises == 1 and h.street_max == 60
    assert h.preflop_action == {4: "raise", 1: "call"}
    ts.on_hole_cards({"cards": ["As", "Ks"]})
    ctx = build_context(ts, {"hand_id": "h1", "pot": 140, "community_cards": [], "turn_token": "x",
                             "players": [{"seat": 2, "name": "me", "stack": 1980}],
                             "valid_actions": [{"action": "fold"}, {"action": "call", "amount": 40},
                                               {"action": "raise", "min": 100, "max": 2000}]})
    assert ctx.to_call == 40 and ctx.my_street_commit == 20 and ctx.position == "BB"
    assert ctx.preflop_raises == 1 and {o["seat"] for o in ctx.active_opponents} == {1, 4}


def test_streets_reset_commits_and_board():
    ts = table()
    ts.on_hand_start({"hand_id": "h1", "seat": 2, "dealer_seat": 0, "blinds": {"small_blind": 10, "big_blind": 20}})
    ts.on_community_cards({"cards": ["2c", "7d", "9h"], "street": "flop"})
    assert ts.hand.street == "flop" and ts.hand.commits == {} and len(ts.hand.board) == 3
    ts.on_community_cards({"cards": ["Kd"], "street": "turn"})  # only the new card
    assert ts.hand.board == ["2c", "7d", "9h", "Kd"]
    ts.on_community_cards({"cards": ["2c", "7d", "9h", "Kd", "As"], "street": "river"})  # full board
    assert ts.hand.board == ["2c", "7d", "9h", "Kd", "As"]


def test_hand_result_updates_stacks():
    ts = table()
    ts.on_hand_start({"hand_id": "h1", "seat": 2, "dealer_seat": 0, "blinds": {"small_blind": 10, "big_blind": 20}})
    rec = ts.on_hand_result({"final_stacks": {"0": 2000, "1": 1990, "2": 2010, "4": 2000}, "shown_cards": {}})
    assert ts.seats[2]["stack"] == 2010 and rec["net"] == 10 and ts.hand is None


def test_in_position():
    seats = [0, 1, 2, 4]
    assert is_in_position(0, [0, 1, 2], 0, seats)          # button is last postflop
    assert not is_in_position(1, [1, 2], 0, seats)
    assert is_in_position(2, [1, 2], 0, seats)
    assert is_in_position(0, [0, 1], 0, [0, 1])            # heads-up: button in position


def test_idle_snapshot_does_not_wipe_hand():
    """Live bug: the server sends table_state (street idle) right before hand_result."""
    ts = table()
    ts.on_hand_start({"hand_id": "h1", "seat": 2, "dealer_seat": 0, "blinds": {"small_blind": 10, "big_blind": 20}})
    ts.on_player_action({"seat": 4, "name": "c", "action": "raise", "amount": 60, "street": "preflop",
                         "stack": 1940, "pot": 90, "contribution_delta": 60})
    ts.install_snapshot({"type": "table_state", "hand_id": "h1", "street": "idle", "seats": []})
    assert ts.hand is not None and len(ts.hand.actions) == 1
    rec = ts.on_hand_result({"hand_id": "h1", "final_stacks": {"2": 1980}})
    assert rec["actions"] and rec["net"] == -20 and rec["dealt"]


def test_replayed_private_hand_start_does_not_steal_our_seat():
    ts = table()  # we are seat 2
    ts.on_hand_start({"hand_id": "h1", "seat": 4, "dealer_seat": 0, "blinds": {"small_blind": 10, "big_blind": 20}})
    assert ts.my_seat == 2


def test_closing_action_labelled_with_next_street_stays_on_its_own_street():
    """Live server: the action that closes a street carries the *next* street's name ("flop",
    or "showdown" when the hand ends), and community_cards only arrives afterwards."""
    from learning.opponent_model import OpponentModel
    ts = table()
    ts.on_hand_start({"hand_id": "h1", "seat": 2, "dealer_seat": 0, "blinds": {"small_blind": 10, "big_blind": 20}})
    ts.on_player_action({"seat": 4, "name": "c", "action": "raise", "amount": 60, "street": "preflop",
                         "contribution_delta": 60, "to_call_before": 20})
    ts.on_player_action({"seat": 0, "name": "a", "action": "fold", "street": "preflop", "contribution_delta": 0,
                         "to_call_before": 60})
    ts.on_player_action({"seat": 1, "name": "b", "action": "fold", "street": "preflop", "contribution_delta": 0,
                         "to_call_before": 50})
    ts.on_player_action({"seat": 2, "name": "me", "action": "call", "street": "flop",  # closes preflop
                         "contribution_delta": 40, "to_call_before": 40})
    h = ts.hand
    assert h.street == "preflop" and h.commits[2] == 60  # booked on preflop, not on the flop
    ts.on_community_cards({"cards": ["2c", "7d", "9h"], "street": "flop"})
    assert h.street == "flop" and h.commits == {} and h.street_max == 0
    ts.on_player_action({"seat": 2, "name": "me", "action": "check", "street": "flop", "contribution_delta": 0,
                         "to_call_before": 0})
    ts.on_player_action({"seat": 4, "name": "c", "action": "raise", "amount": 80, "street": "flop",
                         "contribution_delta": 80, "to_call_before": 0})
    ts.on_player_action({"seat": 2, "name": "me", "action": "fold", "street": "showdown",  # ends the hand
                         "contribution_delta": 0, "to_call_before": 80})
    streets = [a["street"] for a in h.actions]
    assert streets == ["preflop"] * 4 + ["flop"] * 3
    last = h.actions[-1]
    assert last["facing"] and last["facing_aggr"]
    # and seen from another bot: the hand-ending fold counts as folding to aggression
    om = OpponentModel()
    om.observe_hand({"actions": [dict(a, name="x" if a["seat"] == 2 else a["name"]) for a in h.actions]}, my_seat=None)
    assert om.stats["x"]["faced"] == 2 and om.stats["x"]["folded"] == 1  # faced the raise preflop and the bet
    assert om.stats["a"]["faced"] == 1 and om.stats["b"]["faced"] == 1


def test_all_in_reported_with_zero_delta_still_counts_the_whole_stack():
    """Live: an opponent's all_in arrived with contribution_delta 0 and stack_before == stack_after,
    so the re-raise was missed and we 'defended' 87o against a shove as if facing one raise."""
    ts = table()
    ts.on_hand_start({"hand_id": "h1", "seat": 2, "dealer_seat": 0, "blinds": {"small_blind": 10, "big_blind": 20}})
    ts.on_player_action({"seat": 4, "name": "c", "action": "raise", "amount": 43, "street": "preflop",
                         "contribution_delta": 43, "to_call_before": 20, "stack_before": 2000, "stack_after": 1957})
    ts.on_player_action({"seat": 0, "name": "a", "action": "fold", "street": "preflop", "contribution_delta": 0,
                         "to_call_before": 43})
    ts.on_player_action({"seat": 1, "name": "b", "action": "all_in", "amount": None, "street": "preflop",
                         "contribution_delta": 0, "to_call_before": 33, "stack_before": 362, "stack_after": 362})
    h = ts.hand
    assert h.commits[1] == 10 + 362 and h.stacks[1] == 0
    assert h.preflop_raises == 2 and h.street_max == 372
