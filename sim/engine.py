"""A compact no-limit hold'em hand engine (2-6 seats, side pots). Used by the offline simulator
and the fake protocol server. valid_actions follow the Open Poker format.

Simplification: any all-in that raises the bet reopens the action, even a short one.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from engine.cards import card_str
from engine.evaluator import evaluate
from strategy.positions import blind_seats, clockwise_from

STREETS = ("preflop", "flop", "turn", "river")


@dataclass
class Seat:
    seat: int
    name: str
    stack: int
    hole: list[int] = field(default_factory=list)
    commit: int = 0          # this street
    total: int = 0           # this hand
    folded: bool = False
    acted: bool = False      # acted since the last raise

    @property
    def all_in(self) -> bool:
        return self.stack == 0 and not self.folded


class HandEngine:
    def __init__(self, players: list[tuple[int, str, int]], dealer: int, sb: int = 10, bb: int = 20,
                 rng: random.Random | None = None):
        self.rng = rng or random.Random()
        self.sb, self.bb = sb, bb
        self.seats = {s: Seat(s, n, st) for s, n, st in players if st > 0}
        self.order = clockwise_from(list(self.seats), dealer)
        self.dealer = self.order[0]
        deck = list(range(52))
        self.rng.shuffle(deck)
        self.deck = deck
        self.board: list[int] = []
        self.street = "preflop"
        self.max_bet = 0
        self.last_raise = bb
        self.preflop_raises = 0
        self.preflop_action: dict[int, str] = {}
        self.events: list[dict] = []   # player_action / community_cards since last drain
        self.history: list[dict] = []
        self.finished = False
        self.result: dict | None = None
        for s in self.order:
            self.seats[s].hole = [self.deck.pop(), self.deck.pop()]
        sbs, bbs = blind_seats(self.order, self.dealer)
        self._post(sbs, sb)
        self._post(bbs, bb)
        self.max_bet = max(self.seats[sbs].commit, self.seats[bbs].commit)
        self.to_act = self._first_to_act()

    # ------------------------------------------------------------------ helpers
    def _post(self, seat, amt):
        st = self.seats[seat]
        a = min(amt, st.stack)
        st.stack -= a
        st.commit += a
        st.total += a

    @property
    def pot(self) -> int:
        return sum(s.total for s in self.seats.values())

    def live(self) -> list[int]:
        return [s for s in self.order if not self.seats[s].folded]

    def can_act(self, s) -> bool:
        st = self.seats[s]
        return not st.folded and st.stack > 0

    def _first_to_act(self):
        if self.street == "preflop":
            if len(self.order) == 2:
                start_idx = 0  # heads-up: button/SB first preflop
            else:
                start_idx = 3 % len(self.order)
        else:
            start_idx = 1  # first seat left of the button (heads-up: the BB)
        seq = self.order[start_idx:] + self.order[:start_idx]
        for s in seq:
            if self.can_act(s):
                return s
        return None

    def _next_after(self, seat):
        i = self.order.index(seat)
        seq = self.order[i + 1:] + self.order[:i + 1]
        for s in seq:
            st = self.seats[s]
            if self.can_act(s) and (not st.acted or st.commit < self.max_bet):
                return s
        return None

    # ------------------------------------------------------------------ public
    def hole_cards(self, seat) -> list[str]:
        return [card_str(c) for c in self.seats[seat].hole]

    def board_str(self) -> list[str]:
        return [card_str(c) for c in self.board]

    def to_call(self, seat) -> int:
        st = self.seats[seat]
        return min(self.max_bet - st.commit, st.stack)

    def valid_actions(self, seat) -> list[dict]:
        st = self.seats[seat]
        tc = self.max_bet - st.commit
        va = [{"action": "fold"}]
        if tc <= 0:
            va.append({"action": "check"})
        else:
            va.append({"action": "call", "amount": min(tc, st.stack)})
        others_can_act = any(self.can_act(s) for s in self.live() if s != seat)
        if st.stack > tc and others_can_act:
            lo = self.max_bet + max(self.last_raise, self.bb)
            hi = st.commit + st.stack
            if lo < hi:
                va.append({"action": "raise", "min": lo, "max": hi})
            va.append({"action": "all_in", "amount": st.stack})
        elif st.stack > 0 and tc >= st.stack:
            va.append({"action": "all_in", "amount": st.stack})
        return va

    def act(self, seat: int, action: str, amount: int | None = None) -> None:
        assert not self.finished and seat == self.to_act, (seat, self.to_act)
        st = self.seats[seat]
        legal = {v["action"]: v for v in self.valid_actions(seat)}
        if action not in legal:
            action = "check" if "check" in legal else "fold"
        before = st.stack
        tc = self.max_bet - st.commit
        facing = tc > 0
        facing_aggr = facing and (self.street != "preflop" or self.preflop_raises > 0)
        if action == "fold":
            st.folded = True
        elif action == "check":
            pass
        elif action == "call":
            self._put(st, min(tc, st.stack))
        elif action in ("raise", "all_in"):
            target = st.commit + st.stack if action == "all_in" else int(amount)
            if action == "raise":
                r = legal["raise"]
                target = max(r["min"], min(r["max"], target))
            self._put(st, target - st.commit)
            if st.commit > self.max_bet:
                size = st.commit - self.max_bet
                self.last_raise = max(self.last_raise, size)
                self.max_bet = st.commit
                if self.street == "preflop":
                    self.preflop_raises += 1
                    self.preflop_action[seat] = "raise"
                for o in self.seats.values():
                    if o.seat != seat:
                        o.acted = False
        st.acted = True
        if self.street == "preflop" and action in ("call", "all_in") and self.preflop_action.get(seat) != "raise":
            self.preflop_action[seat] = "call"
        elif self.street == "preflop" and action == "check":
            self.preflop_action.setdefault(seat, "check")
        ev = {
            "type": "player_action", "seat": seat, "name": st.name, "action": action,
            "amount": None if action in ("fold", "check") else st.commit, "street": self.street,
            "stack": st.stack, "pot": self.pot, "contribution_delta": before - st.stack,
            "to_call_before": tc,
        }
        self.history.append({**ev, "facing": facing, "facing_aggr": facing_aggr})
        at = len(self.events)
        self._advance(seat)
        # like the live server: an action that closes a street is labelled with the street that
        # comes *next* ("showdown" if the hand is over), and comes before the community_cards
        self.events.insert(at, {**ev, "street": "showdown" if self.finished else self.street})

    def _put(self, st: Seat, amt: int):
        amt = max(0, min(amt, st.stack))
        st.stack -= amt
        st.commit += amt
        st.total += amt

    def _advance(self, last_seat):
        live = self.live()
        if len(live) == 1:
            self._finish()
            return
        nxt = self._next_after(last_seat)
        if nxt is not None:
            self.to_act = nxt
            return
        # betting round over
        actors = [s for s in live if self.can_act(s)]
        while True:
            if self.street == "river":
                self._finish()
                return
            self._deal_next_street()
            if len(actors) >= 2:
                self.to_act = self._first_to_act()
                return
            # everyone (or all but one) is all in: run the board out

    def _deal_next_street(self):
        self.street = STREETS[STREETS.index(self.street) + 1]
        n = 3 if self.street == "flop" else 1
        for _ in range(n):
            self.board.append(self.deck.pop())
        for st in self.seats.values():
            st.commit = 0
            st.acted = False
        self.max_bet = 0
        self.last_raise = self.bb
        self.events.append({"type": "community_cards", "cards": self.board_str(), "street": self.street})

    def _finish(self):
        self.finished = True
        self.to_act = None
        live = self.live()
        payouts = {s: 0 for s in self.seats}
        shown = {}
        if len(live) == 1:
            payouts[live[0]] = self.pot
        else:
            while len(self.board) < 5:
                self.board.append(self.deck.pop())
            scores = {s: evaluate(self.seats[s].hole + self.board) for s in live}
            shown = {str(s): self.hole_cards(s) for s in live}
            prev = 0
            for lvl in sorted({st.total for st in self.seats.values()}):
                layer = sum(min(st.total, lvl) - min(st.total, prev) for st in self.seats.values())
                eligible = [s for s in live if self.seats[s].total >= lvl]
                if layer > 0 and eligible:
                    best = max(scores[s] for s in eligible)
                    winners = [s for s in eligible if scores[s] == best]
                    share, rem = divmod(layer, len(winners))
                    for i, w in enumerate(sorted(winners)):
                        payouts[w] += share + (1 if i < rem else 0)
                elif layer > 0:  # nobody live is eligible (cannot happen with correct totals)
                    payouts[live[0]] += layer
                prev = lvl
        for s, amt in payouts.items():
            self.seats[s].stack += amt
        self.result = {
            "payouts": payouts, "shown_cards": shown, "board": self.board_str(),
            "final_stacks": {str(s): st.stack for s, st in self.seats.items()},
            "net": {s: payouts[s] - self.seats[s].total for s in self.seats},
        }

    def drain_events(self) -> list[dict]:
        ev, self.events = self.events, []
        return ev
