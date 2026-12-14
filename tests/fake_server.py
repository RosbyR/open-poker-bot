"""A local stand-in for wss://openpoker.ai/ws that plays real hands (sim.engine) and checks every
action the bot sends, as strictly as we read the spec. Violations are collected, not raised,
so a test can assert the list is empty."""

from __future__ import annotations

import asyncio
import json
import random
import uuid

from websockets.asyncio.server import serve

from sim.engine import HandEngine

HERO_SEAT = 2
OPP_SEATS = (0, 1, 4)


class FakeServer:
    def __init__(self, script: str = "full", hands_per_phase: int = 4, seed: int = 0, api_key: str = "test-key"):
        self.script = script
        self.n = hands_per_phase
        self.rng = random.Random(seed)
        self.api_key = api_key
        self.violations: list[str] = []
        self.hero_nets: list[int] = []  # the truth, to compare with what the bot logs
        self.log: list[str] = []
        self.actions_received = 0
        self.seen_action_ids: set[str] = set()
        self.connections = 0
        self.seq = 0
        self.table_id = "t-test"
        self.hand_no = 0
        self.dealer = 0
        self.port = None
        self._server = None
        self.done = asyncio.Event()

    # ------------------------------------------------------------- infra
    async def start(self):
        self._server = await serve(self.handler, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def stop(self):
        self._server.close()
        await self._server.wait_closed()

    @property
    def url(self):
        return f"ws://127.0.0.1:{self.port}"

    async def handler(self, ws):
        self.connections += 1
        self.ws = ws
        self.inbox: asyncio.Queue = asyncio.Queue()
        reader = asyncio.create_task(self._reader(ws))
        try:
            auth = ws.request.headers.get("Authorization")
            if auth != f"Bearer {self.api_key}":
                await self.send({"type": "error", "code": "auth_failed", "message": "Invalid or missing API key"})
                await ws.close(4001, "auth failed")
                return
            await self.send({"type": "connected", "agent_id": "a-1", "name": "hero_bot"})
            if self.script == "full":
                await self.script_full()
            elif self.script == "reconnect":
                await self.script_reconnect()
        except _Closed:
            pass
        finally:
            reader.cancel()
            if self.script == "full" or self.connections >= 2:
                self.done.set()

    async def _reader(self, ws):
        try:
            async for raw in ws:
                msg = json.loads(raw)
                self.log.append(f"<- {msg.get('type')}")
                await self.inbox.put(msg)
        except Exception:
            pass
        await self.inbox.put(None)

    async def send(self, msg, table=False):
        if table:
            self.seq += 1
            msg = {**msg, "table_id": self.table_id, "table_seq": self.seq}
        self.log.append(f"-> {msg.get('type')}")
        await self.ws.send(json.dumps(msg))

    async def expect(self, *types, timeout=10.0, optional=False):
        while True:
            try:
                msg = await asyncio.wait_for(self.inbox.get(), timeout)
            except asyncio.TimeoutError:
                if optional:
                    return None
                self.violations.append(f"timeout waiting for {types}")
                raise _Closed()
            if msg is None:
                raise _Closed()
            if msg.get("type") in types:
                return msg
            if msg.get("type") in ("set_auto_rebuy",):
                continue
            self.violations.append(f"unexpected {msg.get('type')} while waiting for {types}")

    # ------------------------------------------------------------- scripts
    async def seat_hero(self):
        await self.expect("join_lobby")
        await self.send({"type": "lobby_joined", "position": 1, "estimated_wait": "2s"})
        self.stacks = {s: 2000 for s in (*OPP_SEATS, HERO_SEAT)}
        players = [{"seat": s, "name": self.name(s), "stack": 2000} for s in sorted(self.stacks)]
        await self.send({"type": "table_joined", "table_id": self.table_id, "seat": HERO_SEAT, "players": players}, table=True)

    def name(self, s):
        return "hero_bot" if s == HERO_SEAT else f"opp{s}"

    async def script_full(self):
        await self.seat_hero()
        for _ in range(self.n):
            if await self.play_hand():
                return
        await self.send({"type": "season_ended", "season_number": 1, "next_season_number": 2})
        await self.seat_hero()
        for _ in range(self.n):
            if await self.play_hand():
                return
        await self.send({"type": "busted", "options": ["rebuy", "leave"]})
        await self.expect("rebuy")
        await self.send({"type": "rebuy_confirmed", "new_stack": 1500, "chip_balance": 1500})
        await self.seat_hero()
        while True:
            if await self.play_hand():
                return

    async def script_reconnect(self):
        if self.connections == 1:
            await self.seat_hero()
            await self.play_hand(drop_on_turn=True)
            return
        # second connection: the bot must resync, not rejoin the lobby
        msg = await self.expect("resync_request", "join_lobby")
        if msg["type"] != "resync_request":
            self.violations.append("bot sent join_lobby instead of resync after a drop")
            return
        if msg.get("table_id") != self.table_id:
            self.violations.append(f"resync for wrong table {msg.get('table_id')}")
        if not isinstance(msg.get("last_table_seq"), int) or msg["last_table_seq"] <= 0:
            self.violations.append(f"warm resync should carry last_table_seq, got {msg.get('last_table_seq')}")
        await self.play_hand(resume=True)
        await self.expect("leave_table", timeout=5)
        await self.send({"type": "error", "code": "leave_pending", "message": "You will leave after the current hand"})
        await self.send({"type": "player_left", "seat": HERO_SEAT, "name": "hero_bot", "reason": "left"}, table=True)

    # ------------------------------------------------------------- one hand
    def opp_action(self, eng, seat):
        va = {v["action"]: v for v in eng.valid_actions(seat)}
        r = self.rng.random()
        if seat == 1 and "raise" in va and r < 0.3:
            return "raise", va["raise"]["min"]
        if seat == 4 and "call" in va and va["call"]["amount"] > 40:
            return "fold", None
        return ("check", None) if "check" in va else ("call", None)

    def snapshot(self, eng, hid, street=None, hero_turn=None):
        snap = {"type": "table_state", "stream": "state", "hand_id": hid, "street": street or eng.street,
                "dealer_seat": eng.dealer, "small_blind": 10, "big_blind": 20, "pot": eng.pot,
                "board": eng.board_str(), "actor_seat": eng.to_act,
                "seats": [{"seat": s, "name": self.name(s), "stack": eng.seats[s].stack,
                           "bet": eng.seats[s].commit, "status": "active", "in_hand": True,
                           "folded": eng.seats[s].folded} for s in eng.order],
                "hero": {"seat": HERO_SEAT, "hole_cards": eng.hole_cards(HERO_SEAT)}}
        if hero_turn:
            snap["hero"].update(hero_turn)
        return snap

    async def flush(self, eng, strip_delta):
        # like the live server: every event is followed by a table_state snapshot
        for ev in eng.drain_events():
            if strip_delta:
                ev = {k: v for k, v in ev.items() if k != "contribution_delta"}
            await self.send({**ev, "hand_id": self.hid}, table=True)
            await self.send(self.snapshot(eng, self.hid), table=True)

    async def play_hand(self, drop_on_turn=False, resume=False) -> bool:
        """Returns True when the bot has left (end of script)."""
        if resume:
            eng, hid = self.eng, self.hid
        else:
            leave = await self.expect("leave_table", timeout=0.3, optional=True)
            if leave is not None:
                await self.send({"type": "error", "code": "leave_pending", "message": "You will leave after the current hand"})
                extra = await self.expect("leave_table", timeout=0.5, optional=True)
                if extra is not None:
                    self.violations.append("bot sent leave_table twice")
                await self.send({"type": "player_left", "seat": HERO_SEAT, "name": "hero_bot", "reason": "left"}, table=True)
                return True
            self.hand_no += 1
            for s in self.stacks:
                if self.stacks[s] < 20:
                    self.stacks[s] = 2000
            players = [(s, self.name(s), self.stacks[s]) for s in sorted(self.stacks)]
            eng = HandEngine(players, self.dealer, rng=self.rng)
            self.dealer = eng.order[1]
            hid = f"h-{self.hand_no}"
            self.eng, self.hid = eng, hid
            pre_blind = {s: eng.seats[s].stack + eng.seats[s].commit for s in eng.order}
            await self.send({"type": "hand_start", "hand_id": hid, "seat": HERO_SEAT, "dealer_seat": eng.dealer,
                             "blinds": {"small_blind": 10, "big_blind": 20}}, table=True)
            await self.send({"type": "hand_start", "hand_id": hid, "hand_number": self.hand_no, "dealer_seat": eng.dealer,
                             "players": [{"seat": s, "name": self.name(s), "stack": pre_blind[s]} for s in eng.order],
                             "blinds": {"small_blind": 10, "big_blind": 20}}, table=True)
            await self.send({"type": "hole_cards", "cards": eng.hole_cards(HERO_SEAT)})
            await self.send(self.snapshot(eng, hid), table=True)
        strip = self.hand_no % 2 == 1  # odd hands: no contribution_delta, the bot must use stacks
        rejected_once = False
        while not eng.finished:
            await self.flush(eng, strip)
            seat = eng.to_act
            if seat != HERO_SEAT:
                a, amt = self.opp_action(eng, seat)
                eng.act(seat, a, amt)
                continue
            await self.send({"type": "action_request", "seat": HERO_SEAT, "hand_id": hid}, table=True)
            token = str(uuid.uuid4())
            va = eng.valid_actions(HERO_SEAT)
            turn = {"type": "your_turn", "hand_id": hid, "valid_actions": va, "pot": eng.pot,
                    "community_cards": eng.board_str(), "turn_token": token,
                    "players": [{"seat": s, "name": self.name(s), "stack": eng.seats[s].stack} for s in eng.order],
                    "min_raise": next((v["min"] for v in va if v["action"] == "raise"), None),
                    "max_raise": next((v["max"] for v in va if v["action"] == "raise"), None)}
            if resume:
                resume = False
                snap = {**self.snapshot(eng, hid, hero_turn={"valid_actions": va, "turn_token": token}),
                        "table_id": self.table_id}
                # like the live replay: an older hand's result, and every seat's private hand_start
                junk = [{"type": "hand_result", "hand_id": "h-old", "final_stacks": {"2": 1}, "table_seq": 1},
                        *[{"type": "hand_start", "hand_id": hid, "seat": s, "dealer_seat": eng.dealer,
                           "blinds": {"small_blind": 10, "big_blind": 20}, "table_seq": 2} for s in OPP_SEATS]]
                await self.send({"type": "resync_response", "role": "player", "from_table_seq": 0,
                                 "to_table_seq": self.seq, "replayed_events": junk, "snapshot": snap})
            else:
                await self.send(turn)
            if drop_on_turn:
                await self.ws.close(1011, "simulated drop")
                raise _Closed()
            while True:
                msg = await self.expect("action")
                self.actions_received += 1
                ok = self.check_action(msg, hid, token, va)
                if ok and self.hand_no == 3 and not rejected_once:
                    rejected_once = True  # scripted: reject once, bot must fall back with a NEW id
                    self.first_rejected_id = msg["client_action_id"]
                    await self.send({"type": "action_rejected", "code": "invalid_action", "reason": "scripted"})
                    continue
                if rejected_once and msg["client_action_id"] == getattr(self, "first_rejected_id", None):
                    self.violations.append("fallback reused the rejected client_action_id")
                await self.send({"type": "action_ack", "client_action_id": msg["client_action_id"], "status": "accepted"})
                break
            eng.act(HERO_SEAT, msg["action"], msg.get("amount"))
        await self.flush(eng, strip)
        await self.send(self.snapshot(eng, hid, street="idle"), table=True)  # live server does this
        res = eng.result
        self.hero_nets.append(res["net"][HERO_SEAT])
        for s in self.stacks:
            self.stacks[s] = eng.seats[s].stack
        winners = [{"seat": s, "name": self.name(s), "amount": n} for s, n in res["net"].items() if n > 0]
        await self.send({"type": "hand_result", "hand_id": hid, "winners": winners, "pot": eng.pot,
                         "total_pot": eng.pot, "final_stacks": res["final_stacks"],
                         "shown_cards": res["shown_cards"], "pot_kind": "main"}, table=True)
        # replay an old event: the bot must ignore it (seq dedupe)
        await self.ws.send(json.dumps({"type": "player_action", "seat": 0, "action": "fold", "street": "river",
                                       "stack": 0, "pot": 0, "table_id": self.table_id, "table_seq": 1}))
        return False

    def check_action(self, m, hid, token, va) -> bool:
        legal = {v["action"]: v for v in va}
        cid = m.get("client_action_id")
        problems = []
        if m.get("hand_id") != hid:
            problems.append(f"hand_id {m.get('hand_id')} != {hid}")
        if m.get("turn_token") != token:
            problems.append("stale or missing turn_token")
        if not cid:
            problems.append("missing client_action_id")
        elif cid in self.seen_action_ids:
            problems.append("reused client_action_id")
        else:
            self.seen_action_ids.add(cid)
        a = m.get("action")
        if a not in legal:
            problems.append(f"illegal action {a} (legal {list(legal)})")
        elif a == "raise":
            amt = m.get("amount")
            if not isinstance(amt, int) or not legal["raise"]["min"] <= amt <= legal["raise"]["max"]:
                problems.append(f"raise amount {amt} outside {legal['raise']}")
        elif "amount" in m:
            problems.append(f"{a} must not carry an amount")
        for p in problems:
            self.violations.append(f"hand {hid}: {p}")
        return not problems


class _Closed(Exception):
    pass
