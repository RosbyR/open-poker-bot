"""Table and hand state, updated from server messages, plus the DecisionContext builder.

The protocol does not report per-street bets in `your_turn` (players only carry seat, name and
stack), and blinds are not sent as player_action events. So we track each seat's street
commitment ourselves: blinds are posted from the button position at hand_start, and each
player_action adds contribution_delta, else stack_before - stack_after, else the drop in that
seat's stack. Amounts that matter are clamped against valid_actions anyway.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from strategy.base import DecisionContext, va_entry
from strategy.positions import blind_seats, is_in_position, seat_positions

STREET_LEN = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}


def _int(x, default=None):
    try:
        return int(x)
    except (TypeError, ValueError):
        return default


@dataclass
class HandState:
    hand_id: str
    dealer_seat: int
    small_blind: int
    big_blind: int
    seats_in_hand: list[int]
    start_stacks: dict[int, int]
    stacks: dict[int, int]
    names: dict[int, str]
    street: str = "preflop"
    hole: list[str] = field(default_factory=list)
    board: list[str] = field(default_factory=list)
    pot: int = 0
    commits: dict[int, int] = field(default_factory=dict)  # this street
    street_max: int = 0
    folded: set[int] = field(default_factory=set)
    actions: list[dict] = field(default_factory=list)
    preflop_raises: int = 0
    preflop_action: dict[int, str] = field(default_factory=dict)
    shown_cards: dict = field(default_factory=dict)


class TableState:
    def __init__(self):
        self.table_id: Optional[str] = None
        self.my_seat: Optional[int] = None
        self.seats: dict[int, dict] = {}  # seat -> {"name", "stack"}
        self.last_table_seq: int = 0
        self.hand: Optional[HandState] = None
        self.small_blind = 10
        self.big_blind = 20

    # ------------------------------------------------------------------ table
    def clear(self) -> None:
        self.__init__()

    def on_table_joined(self, m: dict) -> None:
        if m.get("table_id") != self.table_id:
            self.last_table_seq = 0
        self.table_id = m.get("table_id")
        self.my_seat = _int(m.get("seat"), self.my_seat)
        self.seats = {}
        for p in m.get("players") or []:
            s = _int(p.get("seat"))
            if s is not None:
                self.seats[s] = {"name": p.get("name"), "stack": _int(p.get("stack"), 0)}
        self.hand = None

    def on_player_joined(self, m: dict) -> None:
        s = _int(m.get("seat"))
        if s is not None:
            self.seats[s] = {"name": m.get("name"), "stack": _int(m.get("stack"), 0)}

    def on_player_left(self, m: dict) -> None:
        s = _int(m.get("seat"))
        if s is not None and s != self.my_seat:
            self.seats.pop(s, None)

    # ------------------------------------------------------------------- hand
    def on_hand_start(self, m: dict) -> None:
        bl = m.get("blinds") or {}
        sb = _int(bl.get("small_blind", bl.get("small")), self.small_blind)
        bb = _int(bl.get("big_blind", bl.get("big")), self.big_blind)
        self.small_blind, self.big_blind = sb, bb
        hid = str(m.get("hand_id"))
        # The private hand_start carries our seat; resync replays contain every player's copy,
        # so only trust it when we don't know our seat yet.
        if self.my_seat is None:
            self.my_seat = _int(m.get("seat"), self.my_seat)
        # The public hand_start lists everyone dealt in, with pre-blind stacks: authoritative.
        players = m.get("players")
        if isinstance(players, list) and players:
            for p in players:
                s = _int(p.get("seat"))
                if s is not None:
                    self.seats[s] = {"name": p.get("name"), "stack": _int(p.get("stack"), 0)}
        if self.hand is not None and self.hand.hand_id == hid:
            # second hand_start for the same hand (private + public): refine, don't reset
            if isinstance(players, list) and players:
                dealt = sorted(_int(p.get("seat")) for p in players if _int(p.get("seat")) is not None)
                self.hand.seats_in_hand = dealt
                for s in dealt:
                    self.hand.names[s] = self.seats[s]["name"]
            return
        dealer = _int(m.get("dealer_seat"), 0)
        if isinstance(players, list) and players:
            in_hand = sorted(_int(p.get("seat")) for p in players if _int(p.get("seat")) is not None)
        else:
            in_hand = sorted(s for s, info in self.seats.items() if (info.get("stack") or 0) > 0)
            if self.my_seat is not None and self.my_seat not in in_hand:
                in_hand = sorted(in_hand + [self.my_seat])
        stacks = {s: int(self.seats.get(s, {}).get("stack") or 0) for s in in_hand}
        names = {s: self.seats.get(s, {}).get("name") for s in in_hand}
        h = HandState(
            hand_id=hid, dealer_seat=dealer, small_blind=sb, big_blind=bb,
            seats_in_hand=in_hand, start_stacks=dict(stacks), stacks=stacks, names=names,
        )
        sbs, bbs = blind_seats(in_hand, dealer)
        for seat, amt in ((sbs, sb), (bbs, bb)):
            if seat is None:
                continue
            post = min(amt, h.stacks.get(seat, amt)) if h.stacks.get(seat) else amt
            h.commits[seat] = post
            if seat in h.stacks:
                h.stacks[seat] = max(0, h.stacks[seat] - post)
        h.street_max = bb
        h.pot = sb + bb
        self.hand = h

    def on_hole_cards(self, m: dict) -> None:
        if self.hand is not None:
            self.hand.hole = list(m.get("cards") or [])

    def _new_street(self, street: str) -> None:
        h = self.hand
        h.street = street
        h.commits = {}
        h.street_max = 0

    def on_community_cards(self, m: dict) -> None:
        h = self.hand
        if h is None:
            return
        street = m.get("street") or h.street
        cards = list(m.get("cards") or [])
        if street != h.street:
            self._new_street(street)
        want = STREET_LEN.get(street, len(h.board) + len(cards))
        h.board = cards if len(cards) == want else (h.board + cards)[:5]

    def on_player_action(self, m: dict) -> None:
        h = self.hand
        if h is None:
            return
        seat = _int(m.get("seat"))
        if seat is None:
            return
        # The server labels an action that closes a street with the street that comes *next*
        # ("flop" for the call that ends preflop, "showdown" for the fold that ends the hand),
        # before community_cards arrives. So every action belongs to the street we are on, and
        # only community_cards or a snapshot moves the street forward.
        street = h.street
        act = m.get("action")
        prev = h.commits.get(seat, 0)
        tcb = _int(m.get("to_call_before"))
        facing = tcb > 0 if tcb is not None else prev < h.street_max
        # facing a voluntary bet/raise (not just the big blind): what fold-to-aggression counts
        facing_aggr = facing and (street != "preflop" or h.preflop_raises > 0)
        delta = _int(m.get("contribution_delta"))
        if delta is None:
            sb_, sa_ = _int(m.get("stack_before")), _int(m.get("stack_after"))
            if sb_ is not None and sa_ is not None:
                delta = sb_ - sa_
        new_stack = _int(m.get("stack_after"), _int(m.get("stack")))
        if delta is None and new_stack is not None and seat in h.stacks:
            delta = h.stacks[seat] - new_stack
        if delta is None:
            amt = _int(m.get("amount"), 0)
            delta = (amt - prev) if act == "raise" else (h.street_max - prev) if act == "call" else 0
        delta = max(0, delta)
        if act == "all_in":
            # Live, another player's all-in has come with contribution_delta 0 and stack_before ==
            # stack_after (pre-action values). An all-in always puts the whole stack in.
            whole = _int(m.get("stack_before"), h.stacks.get(seat))
            if whole is not None and whole > delta:
                delta = whole
                new_stack = 0
        h.commits[seat] = prev + delta
        if new_stack is not None:
            h.stacks[seat] = new_stack
        elif seat in h.stacks:
            h.stacks[seat] = max(0, h.stacks[seat] - delta)
        if m.get("name"):
            h.names[seat] = m.get("name")
        raised = h.commits[seat] > h.street_max and act in ("raise", "all_in")
        if h.commits[seat] > h.street_max:
            h.street_max = h.commits[seat]
        if act == "fold":
            h.folded.add(seat)
        if street == "preflop":
            if raised:
                h.preflop_raises += 1
                h.preflop_action[seat] = "raise"
            elif act in ("call", "all_in") and h.preflop_action.get(seat) != "raise":
                h.preflop_action[seat] = "call"
            elif act == "check" and seat not in h.preflop_action:
                h.preflop_action[seat] = "check"
        pot = _int(m.get("pot_after"), _int(m.get("pot")))
        if pot is not None:
            h.pot = pot
        h.actions.append({
            "seat": seat, "name": m.get("name") or h.names.get(seat), "action": act,
            "amount": m.get("amount"), "street": street, "facing": facing,
            "facing_aggr": facing_aggr, "delta": delta,
        })

    def on_your_turn(self, m: dict) -> None:
        h = self.hand
        if h is None or str(m.get("hand_id")) != h.hand_id:
            return
        pot = _int(m.get("pot"))
        if pot is not None:
            h.pot = pot
        cc = m.get("community_cards")
        if isinstance(cc, list) and len(cc) >= len(h.board):
            h.board = list(cc)
            street = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}.get(len(cc))
            if street and street != h.street and STREET_LEN[street] > STREET_LEN.get(h.street, -1):
                self._new_street(street)
        for p in m.get("players") or []:
            s, st = _int(p.get("seat")), _int(p.get("stack"))
            if s is not None and st is not None:
                h.stacks[s] = st
                if p.get("name"):
                    h.names[s] = p.get("name")

    def on_hand_result(self, m: dict) -> dict:
        h = self.hand
        rid = m.get("hand_id")
        if h is not None and rid is not None and str(rid) != h.hand_id:
            h = None  # a result for some other hand: don't touch the current one
        fs = m.get("final_stacks") or {}
        for k, v in fs.items():
            s = _int(k)
            if s is not None and s in self.seats:
                self.seats[s]["stack"] = _int(v, self.seats[s].get("stack"))
        rec = {
            "hand_id": h.hand_id if h else m.get("hand_id"),
            "table_id": self.table_id, "my_seat": self.my_seat,
            "dealt": bool(h is not None and self.my_seat in h.seats_in_hand),
            "hole": h.hole if h else [], "board": h.board if h else [],
            "dealer_seat": h.dealer_seat if h else None,
            "seats": list(h.seats_in_hand) if h else [],
            "names": {str(k): v for k, v in h.names.items()} if h else {},
            "start_stacks": {str(k): v for k, v in h.start_stacks.items()} if h else {},
            "blinds": [h.small_blind, h.big_blind] if h else None,
            "actions": h.actions if h else [],
            "shown_cards": m.get("shown_cards") or {},
            "result": {k: m.get(k) for k in ("winners", "payouts", "pot", "total_pot", "final_stacks", "outcome_kind", "pot_kind")},
        }
        if h is not None and self.my_seat is not None:
            start = h.start_stacks.get(self.my_seat)
            end = _int(fs.get(str(self.my_seat)), None) if fs else None
            rec["my_start_stack"], rec["my_end_stack"] = start, end
            if start is not None and end is not None:
                rec["net"] = end - start
        if h is not None:
            self.hand = None
        return rec

    # --------------------------------------------------------------- snapshot
    def install_snapshot(self, snap: dict, hand_id: Optional[str] = None) -> None:
        """Apply a table_state snapshot.

        The live server pushes one after *every* event (stream "state"), and one comes inside
        resync_response. A snapshot only ever refreshes the current hand (bets, folds, stacks,
        board, who is dealt in); it never ends it. A hand ends at hand_result, or when a new
        hand starts. (Clearing the hand on an "idle" snapshot was the bug that wiped every
        hand's history before hand_result in the first live run.)
        """
        self.small_blind = _int(snap.get("small_blind"), self.small_blind)
        self.big_blind = _int(snap.get("big_blind"), self.big_blind)
        seats = {}
        for s in snap.get("seats") or []:
            seat = _int(s.get("seat"))
            if seat is None or not s.get("name"):
                continue
            seats[seat] = s
            self.seats[seat] = {"name": s.get("name"), "stack": _int(s.get("stack"), 0)}
        hero = snap.get("hero") or {}
        if _int(hero.get("seat")) is not None:
            self.my_seat = _int(hero.get("seat"))
        street = snap.get("street")
        if street not in STREET_LEN:
            return  # idle / between hands / unknown: nothing to refresh, and never clear
        hid = str(hand_id or snap.get("hand_id") or (self.hand.hand_id if self.hand else "unknown"))
        in_hand = sorted(seat for seat, s in seats.items() if s.get("in_hand"))
        if self.hand is None or self.hand.hand_id != hid:  # joined mid-hand, or resync
            stacks = {seat: _int(seats[seat].get("stack"), 0) for seat in in_hand}
            self.hand = HandState(
                hand_id=hid, dealer_seat=_int(snap.get("dealer_seat"), 0),
                small_blind=self.small_blind, big_blind=self.big_blind, seats_in_hand=in_hand,
                start_stacks={k: v + _int(seats[k].get("bet"), 0) for k, v in stacks.items()},
                stacks=stacks, names={seat: seats[seat].get("name") for seat in in_hand},
                street=street,
            )
        h = self.hand
        if STREET_LEN[street] > STREET_LEN.get(h.street, -1):
            h.street = street
        elif STREET_LEN[street] < STREET_LEN.get(h.street, -1):
            return  # an older snapshot than what we have applied: ignore
        h.dealer_seat = _int(snap.get("dealer_seat"), h.dealer_seat)
        board = list(snap.get("board") or [])
        if len(board) >= len(h.board):
            h.board = board
        h.pot = _int(snap.get("pot"), h.pot)
        if in_hand:
            h.seats_in_hand = in_hand
        for seat in in_hand:
            s = seats[seat]
            h.commits[seat] = _int(s.get("bet"), h.commits.get(seat, 0))
            h.stacks[seat] = _int(s.get("stack"), h.stacks.get(seat, 0))
            h.names[seat] = s.get("name") or h.names.get(seat)
            if s.get("folded"):
                h.folded.add(seat)
        h.street_max = max(h.commits.values(), default=0)
        if hero.get("hole_cards"):
            h.hole = list(hero["hole_cards"])


def build_context(ts: TableState, turn: dict) -> DecisionContext:
    h = ts.hand
    va = turn.get("valid_actions") or []
    call = va_entry(va, "call")
    to_call = _int(call.get("amount"), 0) if call else 0
    me = ts.my_seat
    players = turn.get("players") or []
    my_stack = None
    for p in players:
        if _int(p.get("seat")) == me:
            my_stack = _int(p.get("stack"))
    if h is None:  # should not happen; give strategies something coherent
        return DecisionContext(
            hand_id=str(turn.get("hand_id")), hole_cards=[], board=list(turn.get("community_cards") or []),
            street="preflop", pot=_int(turn.get("pot"), 0), to_call=to_call, my_stack=my_stack or 0,
            my_seat=me or 0, dealer_seat=0, players=players, valid_actions=va, big_blind=ts.big_blind,
        )
    if my_stack is None:
        my_stack = h.stacks.get(me, 0)
    active = [s for s in h.seats_in_hand if s not in h.folded]
    opps = [
        {"seat": s, "name": h.names.get(s), "stack": h.stacks.get(s, 0), "preflop_action": h.preflop_action.get(s)}
        for s in active if s != me
    ]
    positions = seat_positions(h.seats_in_hand, h.dealer_seat)
    return DecisionContext(
        hand_id=h.hand_id, hole_cards=list(h.hole), board=list(h.board), street=h.street,
        pot=h.pot, to_call=to_call, my_stack=my_stack, my_seat=me, dealer_seat=h.dealer_seat,
        players=players, valid_actions=va, history=list(h.actions), big_blind=h.big_blind,
        my_street_commit=h.commits.get(me, 0), position=positions.get(me, "?"),
        in_position=is_in_position(me, active, h.dealer_seat, h.seats_in_hand),
        preflop_raises=h.preflop_raises, active_opponents=opps,
    )
