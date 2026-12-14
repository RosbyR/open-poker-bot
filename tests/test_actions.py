from client.actions import ActionBook
from strategy.base import Decision, DecisionContext, concretize, raise_to_for_fraction, validate

VA_FULL = [{"action": "fold"}, {"action": "call", "amount": 20},
           {"action": "raise", "min": 40, "max": 2000}, {"action": "all_in", "amount": 2000}]
VA_CHECK = [{"action": "fold"}, {"action": "check"}, {"action": "raise", "min": 20, "max": 1500},
            {"action": "all_in", "amount": 1500}]
VA_SHORT = [{"action": "fold"}, {"action": "all_in", "amount": 15}]


def ctx(va, pot=30, to_call=20, commit=0, stack=2000):
    return DecisionContext(hand_id="h", hole_cards=["As", "Kd"], board=[], street="preflop", pot=pot,
                           to_call=to_call, my_stack=stack, my_seat=0, dealer_seat=0, players=[],
                           valid_actions=va, my_street_commit=commit)


def test_validate_clamps_raise_to_range():
    assert validate(Decision("raise", 10), VA_FULL) == Decision("raise", 40)
    assert validate(Decision("raise", 99999), VA_FULL) == Decision("raise", 2000)
    assert validate(Decision("raise", None), VA_FULL).amount == 40


def test_validate_never_illegal():
    assert validate(Decision("check"), VA_FULL).action == "fold"      # never auto-call
    assert validate(Decision("fold"), VA_CHECK).action == "check"     # free check beats folding
    assert validate(Decision("raise", 100), VA_SHORT).action == "all_in"
    assert validate(Decision("call"), VA_SHORT).action == "fold"


def test_raise_is_a_raise_to_total():
    c = ctx(VA_FULL, pot=30, to_call=20, commit=0)
    # facing the BB from the button: max bet 20; pot after call 50; half pot -> 20 + 25
    assert raise_to_for_fraction(c, 0.5) == 45
    assert concretize("raise_pot", c) == Decision("raise", 70)
    # with chips already in (BB facing a raise to 60: commit 20, to_call 40, pot 90)
    c2 = ctx(VA_FULL, pot=90, to_call=40, commit=20)
    assert raise_to_for_fraction(c2, 1.0) == 60 + 130


def test_concretize_maps_to_legal():
    for va in (VA_FULL, VA_CHECK, VA_SHORT):
        legal = {v["action"] for v in va}
        for a in ("fold", "passive", "raise_half", "raise_pot", "all_in"):
            assert concretize(a, ctx(va)).action in legal


def test_action_payloads_are_idempotent_and_canonical():
    book = ActionBook()
    p1 = book.build(Decision("call"), "h1", "tok")
    p2 = book.build(Decision("raise", 60), "h1", "tok")
    assert "amount" not in p1 and p2["amount"] == 60
    assert p1["client_action_id"] != p2["client_action_id"]
    assert book.get(p1["client_action_id"]) == p1


def test_raise_that_would_leave_a_stub_becomes_all_in():
    """Live: a pot-size re-raise went to 1558 and left 99 behind."""
    from strategy.base import DecisionContext, concretize
    va = [{"action": "fold"}, {"action": "call", "amount": 258}, {"action": "raise", "min": 628, "max": 1657},
          {"action": "all_in", "amount": 1657}]
    ctx = DecisionContext(hand_id="h", hole_cards=["Qc", "6c"], board=["9c", "4c", "5c"], street="flop", pot=982,
                          to_call=258, my_stack=1545, my_seat=3, dealer_seat=1, players=[], valid_actions=va,
                          my_street_commit=112)
    assert concretize("raise_pot", ctx).action == "all_in"
    deep = DecisionContext(**{**ctx.__dict__, "my_stack": 9000,
                              "valid_actions": [dict(v, max=9112) if v["action"] == "raise" else v for v in va]})
    assert concretize("raise_pot", deep).action == "raise"
