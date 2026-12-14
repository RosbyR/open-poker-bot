"""Connection, lifecycle and action loop (spec sections 2-6). Strategy-agnostic.

State machine:
  CONNECTING -> AUTHENTICATED -> QUEUED -> SEATED -> (busted | table_closed | season_ended)
  -> OFF_TABLE -> QUEUED ...;  socket drop -> reconnect + resync (120 s seat hold).

Guarantees we enforce here, whatever the strategy does:
  * every action sent is in the latest valid_actions (strategy.base.validate)
  * the strategy gets `decision_budget` seconds, then check/fold is sent instead
  * a decision for an older your_turn is never sent (turn tokens are compared)
  * the API key is never logged
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from collections import deque
from typing import Optional

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from handlog.hand_logger import HandLogger
from strategy.base import Decision, Strategy, safe_fallback, validate

from .actions import ActionBook
from .rest import RestClient
from .state import TableState, build_context

log = logging.getLogger("bot")


class AuthFailed(Exception):
    pass


class Bot:
    def __init__(
        self,
        api_key: str,
        strategy: Strategy,
        hand_logger: HandLogger,
        ws_url: str = "wss://openpoker.ai/ws",
        rest: Optional[RestClient] = None,
        buy_in: int = 2000,
        decision_budget: float = 5.0,
        auto_rebuy: bool = False,
        max_hands: Optional[int] = None,
        trace_path: Optional[str] = None,
    ):
        self._api_key = api_key
        self.strategy = strategy
        self.hand_logger = hand_logger
        self.ws_url = ws_url
        self.rest = rest
        self.buy_in = buy_in
        self.budget = decision_budget
        self.auto_rebuy = auto_rebuy
        self.max_hands = max_hands
        self.trace_path = trace_path  # if set, every received message is appended here as JSON

        self.state = TableState()
        self.book = ActionBook()
        self.ws = None
        self.phase = "CONNECTING"
        self.turn: Optional[dict] = None
        self.decision_task: Optional[asyncio.Task] = None
        self.background: set[asyncio.Task] = set()
        self.hand_decisions: list[dict] = []
        self.hand_started_at: Optional[float] = None
        self.session_ok = False  # the server sent "connected" on the current socket
        self.hands_played = 0
        self.stats = {"timeouts": 0, "rejections": {}, "fallbacks": 0, "actions": 0}
        self.leaving = False
        self.left = asyncio.Event()
        self.stopping = False
        self.recovering = False
        self._last_join = 0.0
        self._connects: deque[float] = deque()

    # ================================================================ plumbing
    async def send(self, msg: dict) -> None:
        if self.ws is None:
            return
        try:
            await self.ws.send(json.dumps(msg))
        except ConnectionClosed:
            log.debug("send of %s failed: socket closed", msg.get("type"))
            return
        if msg.get("type") != "action":
            log.debug("-> %s", msg.get("type"))

    def _spawn(self, coro) -> asyncio.Task:
        t = asyncio.create_task(coro)
        self.background.add(t)
        t.add_done_callback(self.background.discard)
        return t

    async def _respect_connect_rate(self) -> None:
        now = time.monotonic()
        while self._connects and now - self._connects[0] > 60:
            self._connects.popleft()
        if len(self._connects) >= 9:  # limit is 10/min; keep one spare
            await asyncio.sleep(60 - (now - self._connects[0]) + 1)
        self._connects.append(time.monotonic())

    # ================================================================ main loop
    async def run(self) -> None:
        backoff = 1.0
        try:
            while not self.stopping:
                await self._respect_connect_rate()
                self.session_ok = False
                try:
                    async with connect(
                        self.ws_url,
                        additional_headers={"Authorization": f"Bearer {self._api_key}"},
                        open_timeout=15, ping_interval=20, ping_timeout=20, max_size=2**22,
                    ) as ws:
                        self.ws = ws
                        self.phase = "CONNECTING"
                        try:
                            await self._session(ws)
                        except asyncio.CancelledError:
                            await self._graceful_leave()  # Ctrl+C: leave while the socket is still open
                            raise
                        if ws.close_code == 4001:
                            raise AuthFailed()
                except AuthFailed:
                    log.error("authentication failed (bad or missing OPEN_POKER_API_KEY); not retrying")
                    raise
                except InvalidStatus as e:
                    if getattr(e.response, "status_code", None) in (401, 403):
                        log.error("authentication rejected (HTTP %s); not retrying", e.response.status_code)
                        raise AuthFailed() from None
                    log.warning("connect rejected: %s", e)
                except (OSError, ConnectionClosed, asyncio.TimeoutError) as e:
                    rc = getattr(e, "rcvd", None)
                    detail = f" (close code {rc.code}, reason {rc.reason!r})" if rc else (
                        " (no close frame)" if isinstance(e, ConnectionClosed) else f": {e}")
                    log.warning("connection lost: %s%s", type(e).__name__, detail)
                finally:
                    self.ws = None
                # back off unless the server actually let us in: during an outage the handshake
                # succeeded and the socket dropped at once, so resetting on the handshake alone
                # retried every ~1.5 s
                if self.session_ok:
                    backoff = 1.0
                if self.stopping:
                    break
                delay = backoff + random.uniform(0, backoff / 2)
                log.info("reconnecting in %.1fs", delay)
                await asyncio.sleep(delay)
                backoff = min(backoff * 2, 30.0)
        finally:
            await self._drain_background()

    async def _session(self, ws) -> None:
        async for raw in ws:
            try:
                msg = json.loads(raw)
            except (TypeError, ValueError):
                log.warning("non-JSON message ignored")
                continue
            if not isinstance(msg, dict):
                continue
            await self.handle(msg)
            if self.stopping:
                return

    async def _graceful_leave(self) -> None:
        ws = self.ws
        if ws is None or self.state.table_id is None:
            return
        log.info("leaving table...")
        self.leaving = True
        try:
            await self.send({"type": "leave_table"})

            async def read_until_left():
                async for raw in ws:
                    try:
                        await self.handle(json.loads(raw))
                    except (TypeError, ValueError):
                        pass
                    if self.left.is_set():
                        return

            await asyncio.wait_for(read_until_left(), timeout=10)
        except (asyncio.TimeoutError, ConnectionClosed, OSError):
            pass
        finally:
            try:
                await ws.close()
            except Exception:
                pass
        log.info("left table")

    async def _drain_background(self) -> None:
        if self.background:
            await asyncio.wait(list(self.background), timeout=5)

    def stop(self) -> None:
        self.stopping = True

    # ================================================================ lobby
    async def join_lobby(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_join < 5:
            return  # never spam join_lobby
        self._last_join = now
        self.recovering = False
        await self.send({"type": "join_lobby", "buy_in": int(self.buy_in)})
        await self.send({"type": "set_auto_rebuy", "enabled": bool(self.auto_rebuy)})
        self.phase = "QUEUED"

    async def resync(self, table_id: str, last_seq: int) -> None:
        self.recovering = True
        await self.send({"type": "resync_request", "table_id": table_id, "last_table_seq": int(last_seq)})

    async def _on_connected(self, msg: dict) -> None:
        self.phase = "AUTHENTICATED"
        self.session_ok = True
        log.info("connected as %s", msg.get("name"))
        # anything decided on the previous socket is stale now: the resync will hand us a new token
        self.turn = None
        if self.decision_task and not self.decision_task.done():
            self.decision_task.cancel()
        if self.state.table_id:  # warm reconnect
            await self.resync(self.state.table_id, self.state.last_table_seq)
            return
        active = None
        if self.rest is not None:
            try:
                active = await self.rest.active_game()
            except Exception as e:
                log.warning("active-game lookup failed: %s", type(e).__name__)
        if active and active.get("playing") and active.get("table_id"):
            self.state.table_id = active["table_id"]
            await self.resync(active["table_id"], 0)
        else:
            await self.join_lobby(force=True)

    # ================================================================ dispatch
    async def handle(self, msg: dict, replay: bool = False) -> None:
        t = msg.get("type")
        if self.trace_path and not replay:
            with open(self.trace_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"rx": time.time(), **msg}) + "\n")
        seq = msg.get("table_seq")
        if (
            isinstance(seq, int) and t != "resync_response"
            and msg.get("table_id") is not None and msg.get("table_id") == self.state.table_id
        ):
            if seq <= self.state.last_table_seq:
                return  # already applied
            self.state.last_table_seq = seq
        handler = getattr(self, f"on_{t}", None)
        if handler is None:
            log.debug("unhandled message type %r", t)
            return
        try:
            if t == "your_turn":
                await handler(msg, replay=replay)
            else:
                await handler(msg)
        except AuthFailed:
            raise
        except Exception:
            log.exception("handler for %s failed", t)

    # ---------------------------------------------------------------- server messages
    async def on_connected(self, m):
        await self._on_connected(m)

    async def on_error(self, m):
        code = m.get("code")
        if code == "leave_pending":
            log.info("leave accepted: we leave when the current hand ends")
            return
        log.warning("server error %s: %s", code, m.get("message"))
        if code == "auth_failed":
            self.stopping = True
            raise AuthFailed()
        if code == "already_seated":
            tid = m.get("table_id")
            if tid:
                self.state.table_id = tid
                if m.get("seat") is not None:
                    self.state.my_seat = int(m["seat"])
                await self.resync(tid, 0)
        elif code in ("insufficient_season_chips", "insufficient_funds"):
            await self.send({"type": "rebuy", "amount": 0})
        elif code == "cannot_rebuy":
            # rebuys are only allowed with a balance under the 1,000 minimum buy-in; with more
            # than that left, just sit down again (join_lobby buys in from the balance)
            if not self.leaving and not self.stopping:
                await self.join_lobby(force=True)
        elif code == "rebuy_off_table_only":
            # Live 2026-12-13: the server now refuses a rebuy while we're still seated after a
            # bust ("Rebuy is only available after you leave the table") and the bot sat idle.
            # Leave, then sit down again: join_lobby buys in from the balance, and a balance
            # too low for that gets insufficient_funds -> rebuy (now off-table) -> rejoin.
            if not self.leaving and not self.stopping:
                self._spawn(self._leave_then_rejoin())
        elif code == "already_in_lobby":
            self.phase = "QUEUED"
        elif code == "rate_limited" and self.state.table_id is None and not self.leaving:
            self._spawn(self._delayed_join(60))  # e.g. rebuy cooldown: try the lobby again later
        elif code in ("no_active_season", "lobby_full", "season_buy_in_failed"):
            self._spawn(self._delayed_join(60 if code == "no_active_season" else 30))
        elif code in ("not_at_table", "table_not_found"):
            self.state.clear()
            if self.leaving:
                self.left.set()
            else:
                await self.join_lobby()

    async def _leave_then_rejoin(self, pause: float = 2.0):
        await self.send({"type": "leave_table"})
        await asyncio.sleep(pause)
        self.state.clear()
        if not self.leaving and not self.stopping:
            await self.join_lobby(force=True)

    async def _delayed_join(self, delay: float):
        await asyncio.sleep(delay)
        if self.state.table_id is None and not self.stopping:
            await self.join_lobby(force=True)

    async def on_lobby_joined(self, m):
        self.phase = "QUEUED"
        log.info("in lobby (position %s, est. wait %s)", m.get("position"), m.get("estimated_wait"))

    async def on_table_joined(self, m):
        self.state.on_table_joined(m)
        self.phase = "SEATED"
        self.recovering = False
        log.info("seated at %s seat %s", m.get("table_id"), m.get("seat"))

    async def on_player_joined(self, m):
        self.state.on_player_joined(m)

    async def on_player_left(self, m):
        seat = m.get("seat")
        if seat is not None and self.state.my_seat is not None and int(seat) == self.state.my_seat:
            log.info("we left the table (%s)", m.get("reason"))
            self.state.clear()
            self.phase = "OFF_TABLE"
            if self.leaving:
                self.left.set()
            elif m.get("reason") != "busted":
                await self.join_lobby()
            return
        self.state.on_player_left(m)

    async def on_hand_start(self, m):
        first = self.state.hand is None or self.state.hand.hand_id != str(m.get("hand_id"))
        self.state.on_hand_start(m)
        if first:  # the private and the public hand_start both arrive; keep the first clock
            self.hand_started_at = time.time()
            self.hand_decisions = []
        self.turn = None

    async def on_hole_cards(self, m):
        self.state.on_hole_cards(m)

    async def on_community_cards(self, m):
        self.state.on_community_cards(m)

    async def on_player_action(self, m):
        self.state.on_player_action(m)

    async def on_action_request(self, m):
        pass  # public "seat X to act" broadcast; our own turn comes as your_turn

    async def on_action_ack(self, m):
        log.debug("ack %s %s", m.get("client_action_id"), m.get("status"))

    async def on_your_turn(self, m, replay: bool = False):
        if replay:
            return  # private messages are not replayed, but be safe
        self.state.on_your_turn(m)
        self.turn = m
        if self.decision_task and not self.decision_task.done():
            self.decision_task.cancel()
        self.decision_task = asyncio.create_task(self._decide_and_act(m))

    async def on_hand_result(self, m):
        rec = self.state.on_hand_result(m)
        rec["started_ts"] = self.hand_started_at
        rec["decisions"] = self.hand_decisions
        self.hand_decisions = []
        self.turn = None
        self._spawn(self._finish_hand(rec))
        if not rec.get("dealt"):
            return  # a hand we watched (joined mid-hand / sitting out): not counted
        self.hands_played += 1
        if self.max_hands and self.hands_played >= self.max_hands and not self.leaving:
            log.info("reached max_hands=%s, leaving", self.max_hands)
            self.leaving = True  # set now, so later results can't queue a second leave
            self._spawn(self._leave_after_hand())

    async def _leave_after_hand(self, timeout: float = 180):
        self.leaving = True
        await self.send({"type": "leave_table"})
        try:
            # the server may answer leave_pending and remove us only when the hand ends
            await asyncio.wait_for(self.left.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            log.warning("no leave confirmation after %.0fs; closing anyway", timeout)
        self.stopping = True
        if self.ws is not None:
            await self.ws.close()

    async def _finish_hand(self, rec: dict):
        try:
            await asyncio.to_thread(self.strategy.on_hand_end, rec)
        except Exception:
            log.exception("strategy.on_hand_end failed")
        self.hand_logger.write(rec)

    async def on_busted(self, m):
        log.info("busted (auto_rebuy=%s)", self.auto_rebuy)
        self.state.clear()
        self.phase = "OFF_TABLE"
        if not self.auto_rebuy:
            await self.send({"type": "rebuy", "amount": 0})

    async def on_rebuy_confirmed(self, m):
        log.info("rebuy confirmed: stack %s, balance %s", m.get("new_stack"), m.get("chip_balance"))
        if self.state.table_id is None and not self.leaving:
            await self.join_lobby(force=True)

    async def on_auto_rebuy_set(self, m):
        log.info("auto rebuy %s", "on" if m.get("enabled") else "off")

    async def on_auto_rebuy_scheduled(self, m):
        cd = float(m.get("cooldown_seconds") or 0)
        log.info("auto rebuy scheduled in %.0fs", cd)
        self._spawn(self._delayed_join(cd + 2))

    async def on_chips_skimmed(self, m):
        log.info("chips skimmed: %s", m.get("excess"))

    async def on_table_closed(self, m):
        log.info("table closed: %s", m.get("reason"))
        self.state.clear()
        self.phase = "OFF_TABLE"
        if self.leaving:
            self.left.set()
        else:
            # give the server a moment to release the closed table: joining at once raced it
            # every time (already_seated, then not_at_table) before landing in the lobby anyway
            self._spawn(self._rejoin_after(1.0))

    async def _rejoin_after(self, delay: float):
        await asyncio.sleep(delay)
        if not self.leaving and not self.stopping and self.state.table_id is None:
            await self.join_lobby(force=True)

    async def on_season_ended(self, m):
        log.info("season %s ended; next is %s", m.get("season_number"), m.get("next_season_number"))
        self.state.clear()
        self.phase = "OFF_TABLE"
        if not self.leaving:
            await self.join_lobby(force=True)

    async def on_table_state(self, m):
        self.state.install_snapshot(m, m.get("hand_id"))

    async def on_resync_response(self, m):
        if m.get("role") != "player":
            log.info("resync: not seated (role=%s); rejoining lobby", m.get("role"))
            self.state.clear()
            await self.join_lobby(force=True)
            return
        snap = m.get("snapshot") or {}
        hero = snap.get("hero") or {}
        if hero.get("seat") is not None:
            self.state.my_seat = int(hero["seat"])  # before replay: replays hold everyone's hand_start
        if snap.get("table_id") or m.get("table_id"):
            self.state.table_id = snap.get("table_id") or m.get("table_id")
        current = str(snap.get("hand_id") or m.get("hand_id") or "")
        # Replay only the hand in progress (rebuilds its action history); older hands, their
        # results and the per-seat private copies are history we must not act or count on.
        for ev in m.get("replayed_events") or []:
            if (isinstance(ev, dict) and current and str(ev.get("hand_id")) == current
                    and ev.get("type") in ("hand_start", "player_action", "community_cards")):
                await self.handle(ev, replay=True)
        if snap.get("table_id"):
            self.state.table_id = snap["table_id"]
        to_seq = m.get("to_table_seq")
        if isinstance(to_seq, int):
            self.state.last_table_seq = max(self.state.last_table_seq, to_seq)
        self.state.install_snapshot(snap, snap.get("hand_id"))
        self.recovering = False
        self.phase = "SEATED"
        hero = snap.get("hero") or {}
        if hero.get("valid_actions") and hero.get("turn_token") and self.state.hand is not None:
            turn = {
                "type": "your_turn", "hand_id": self.state.hand.hand_id,
                "valid_actions": hero["valid_actions"], "turn_token": hero["turn_token"],
                "pot": snap.get("pot"), "community_cards": snap.get("board") or [], "players": [],
            }
            log.info("resync: it is our turn, acting now")
            self.turn = turn
            self.decision_task = asyncio.create_task(self._decide_and_act(turn))

    async def on_action_rejected(self, m):
        code = m.get("code")
        self.stats["rejections"][code] = self.stats["rejections"].get(code, 0) + 1
        log.warning("action rejected: %s (%s)", code, m.get("reason"))
        turn = self.turn
        if code == "invalid_action" and turn is not None:
            d = safe_fallback(turn.get("valid_actions") or [])
            await self.send(self.book.build(d, str(turn.get("hand_id")), turn.get("turn_token")))
        elif code == "action_id_conflict" and turn is not None:
            cid = (m.get("details") or {}).get("client_action_id")
            payload = self.book.get(cid) if cid else None
            if payload:
                await self.send(payload)
        elif code in ("missing_action_id", "legacy_action_protocol"):
            log.error("protocol bug: %s", code)
        elif code in ("not_at_table", "table_not_found"):
            self.state.clear()
            if self.leaving:
                self.left.set()
            else:
                await self.join_lobby()
        # stale_turn_token / stale_hand_action / not_your_turn / no_hand_in_progress: wait

    # ================================================================ deciding
    async def _decide_and_act(self, turn: dict) -> None:
        t0 = time.monotonic()
        va = turn.get("valid_actions") or []
        try:
            ctx = build_context(self.state, turn)
        except Exception:
            log.exception("could not build context")
            ctx = None
        source = "strategy"
        decision: Decision
        if ctx is None:
            decision, source = safe_fallback(va), "error"
        else:
            try:
                decision = await asyncio.wait_for(asyncio.to_thread(self.strategy.decide, ctx), self.budget)
            except asyncio.TimeoutError:
                decision, source = safe_fallback(va), "timeout"
                self.stats["timeouts"] += 1
            except asyncio.CancelledError:
                return
            except Exception:
                log.exception("strategy failed")
                decision, source = safe_fallback(va), "error"
        if source != "strategy":
            self.stats["fallbacks"] += 1
        final = validate(decision, va)
        if self.turn is not turn:
            return  # a newer your_turn replaced this one: never send stale actions
        payload = self.book.build(final, str(turn.get("hand_id")), turn.get("turn_token"))
        await self.send(payload)
        self.stats["actions"] += 1
        latency = (time.monotonic() - t0) * 1000
        self.hand_decisions.append({
            "street": ctx.street if ctx else None, "pot": ctx.pot if ctx else None,
            "to_call": ctx.to_call if ctx else None, "position": ctx.position if ctx else None,
            "action": final.action, "amount": final.amount, "source": source,
            "latency_ms": round(latency, 1), "client_action_id": payload["client_action_id"],
            "meta": getattr(decision, "meta", {}),
        })
        log.info(
            "hand %s %s: %s%s (%s, %.0f ms)", turn.get("hand_id"), ctx.street if ctx else "?",
            final.action, f" {final.amount}" if final.amount else "", source, latency,
        )
