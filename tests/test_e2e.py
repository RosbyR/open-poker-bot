"""End-to-end: the real Bot class against the fake server, over a real websocket."""

import asyncio
import json

import pytest

from client.bot import AuthFailed, Bot
from handlog.hand_logger import HandLogger
from strategy.check_fold import CheckFold
from strategy.ensemble import EnsembleStrategy
from strategy.experts import default_experts
from strategy.range_only import RangeOnly
from strategy.ranges import RangeChart

from .fake_server import FakeServer

N = 4  # hands per phase


async def _run(server: FakeServer, strategy, tmp_path, max_hands, api_key="test-key", timeout=90):
    await server.start()
    bot = Bot(api_key=api_key, strategy=strategy, hand_logger=HandLogger(tmp_path / "logs"),
              ws_url=server.url, rest=None, decision_budget=3.0, max_hands=max_hands)
    try:
        await asyncio.wait_for(bot.run(), timeout)
    finally:
        await server.stop()
    return bot


def _hands_logged(tmp_path):
    lines = []
    for f in (tmp_path / "logs").glob("hands-*.jsonl"):
        lines += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    return lines


@pytest.mark.parametrize("which", ["check_fold", "range", "ensemble"])
def test_full_lifecycle(tmp_path, which):
    """join -> hands -> season_end -> rejoin -> hands -> bust -> rebuy -> rejoin -> hands -> leave."""
    chart = RangeChart.load("ranges.toml")
    strategy = {
        "check_fold": lambda: CheckFold(),
        "range": lambda: RangeOnly(chart, sims=150),
        "ensemble": lambda: EnsembleStrategy(default_experts(chart), str(tmp_path / "learners.json"),
                                             {"range": 3.0}, feature_sims=150, value_sims=100),
    }[which]()
    server = FakeServer("full", hands_per_phase=N, seed=7)
    total = 2 * N + 3
    bot = asyncio.run(_run(server, strategy, tmp_path, max_hands=total))
    assert server.violations == [], server.violations
    assert bot.hands_played == total
    assert bot.stats["timeouts"] == 0
    assert server.actions_received > 0
    logged = _hands_logged(tmp_path)
    assert len(logged) == total
    assert all("decisions" in h for h in logged)
    # regression for the first live run: hand history and chip results must survive the
    # table_state snapshots the server sends after every event (incl. an "idle" one)
    logged.sort(key=lambda h: h["ts"])
    assert all(h.get("dealt") for h in logged)
    assert all(h["actions"] for h in logged), "hand history was wiped before hand_result"
    assert [h.get("net") for h in logged] == server.hero_nets
    # every hand also gets a readable hand history, with each action on its real street
    md = "".join(f.read_text(encoding="utf-8") for f in (tmp_path / "logs").glob("hands-*.md"))
    assert md.count("### ") == total
    assert all(a["street"] in ("preflop", "flop", "turn", "river") for h in logged for a in h["actions"])
    if which == "ensemble":
        assert (tmp_path / "learners.json").exists()
        assert any(h.get("learning") for h in logged)


def test_reconnect_resyncs_and_acts(tmp_path):
    server = FakeServer("reconnect", seed=3)
    bot = asyncio.run(_run(server, CheckFold(), tmp_path, max_hands=1))
    assert server.connections == 2
    assert server.violations == [], server.violations
    assert server.actions_received >= 1


def test_bad_key_stops(tmp_path):
    server = FakeServer("full")
    with pytest.raises(AuthFailed):
        asyncio.run(_run(server, CheckFold(), tmp_path, max_hands=1, api_key="wrong", timeout=20))
    assert server.connections == 1


def test_cannot_rebuy_with_chips_left_rejoins_the_lobby(tmp_path):
    """Live: after a bust with ~3,000 balance left, rebuy was refused ('you still have chips')
    and the bot sat idle off-table. It must sit down again instead."""
    from client.bot import Bot
    from handlog.hand_logger import HandLogger
    bot = Bot("k", CheckFold(), HandLogger(tmp_path))
    calls = []

    async def fake_join(force=False):
        calls.append(force)
    bot.join_lobby = fake_join
    asyncio.run(bot.on_error({"type": "error", "code": "cannot_rebuy", "message": "Cannot rebuy - you still have chips."}))
    assert calls == [True]


def test_rebuy_refused_at_the_table_leaves_then_rejoins(tmp_path):
    """Live 2026-12-13: after a bust the server answered the rebuy with rebuy_off_table_only and
    the bot sat idle at the table. It must leave, then sit down again."""
    from client.bot import Bot
    from handlog.hand_logger import HandLogger
    bot = Bot("k", CheckFold(), HandLogger(tmp_path))
    sent, joins = [], []

    async def fake_send(msg):
        sent.append(msg["type"])

    async def fake_join(force=False):
        joins.append(force)
    bot.send = fake_send
    bot.join_lobby = fake_join

    async def scenario():
        await bot.on_error({"type": "error", "code": "rebuy_off_table_only",
                            "message": "Rebuy is only available after you leave the table."})
        await asyncio.gather(*list(bot.background))  # leave, a 2 s pause, then rejoin
    asyncio.run(scenario())
    assert sent == ["leave_table"] and joins == [True]


def test_backoff_grows_when_the_server_drops_every_connection(tmp_path, caplog):
    """Outage, 2026-12-12: the handshake succeeded, then the socket dropped with no close frame.
    The bot reset its backoff on every handshake and retried every ~1.5 s."""
    import logging
    import re
    from websockets.asyncio.server import serve
    from client.bot import Bot
    from handlog.hand_logger import HandLogger

    async def drop(ws):
        ws.transport.abort()  # no close frame, like the outage

    async def scenario():
        async with serve(drop, "127.0.0.1", 0) as srv:
            port = srv.sockets[0].getsockname()[1]
            bot = Bot("k", CheckFold(), HandLogger(tmp_path), ws_url=f"ws://127.0.0.1:{port}")
            task = asyncio.create_task(bot.run())
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=8.5)
            except asyncio.TimeoutError:
                bot.stopping = True
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass

    with caplog.at_level(logging.INFO, logger="bot"):
        asyncio.run(scenario())
    delays = [float(m.group(1)) for r in caplog.records
              if (m := re.search(r"reconnecting in ([\d.]+)s", r.getMessage()))]
    assert len(delays) >= 3, delays
    assert delays[2] >= 4.0, delays  # 1-1.5, then 2-3, then 4-6 s
    assert any("no close frame" in r.getMessage() for r in caplog.records)
