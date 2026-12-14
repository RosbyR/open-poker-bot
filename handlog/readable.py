"""Readable hand histories: one Markdown block per hand, rendered from the JSONL record.

Each block shows the cards, every action by street with our decisions annotated (context,
equity vs price, the vote, the expert weights, latency), the result, and what the learner
took from the hand (option values and expert losses). The bot appends a block to
logs/hands-YYYYMMDD.md as each hand ends; `python -m tools.hand_history` re-renders old logs.
"""

from __future__ import annotations

import time

from strategy.positions import seat_positions

STREETS = ("preflop", "flop", "turn", "river", "showdown")
BOARD_AT = {"flop": 3, "turn": 4, "river": 5, "showdown": 5}
SHORT = {"raise_half": "raise ½", "raise_pot": "raise pot", "all_in": "all-in", "passive": "check/call"}


def _fmt_vote_key(k: str) -> str:
    action, _, amount = k.partition(":")
    return action if amount in ("", "None") else f"{action} {amount}"


def _fmt_action(a: dict) -> str:
    act = a.get("action")
    if act == "raise":
        return f"raise to {a.get('amount')}"
    if act in ("call", "all_in"):
        return f"{act.replace('_', '-')} {a.get('delta')}"
    return str(act)


def _top(d: dict, n: int = 3, fmt=lambda k: k) -> str:
    items = sorted(d.items(), key=lambda kv: -kv[1])[:n]
    return ", ".join(f"{fmt(k)} {v:.2f}" for k, v in items if v > 0.005)


def _decision_note(d: dict) -> str:
    m = d.get("meta") or {}
    parts = []
    if m.get("context"):
        parts.append(f"`{m['context']}`")
    if "eq" in m:
        parts.append(f"equity {m['eq']:.0%} vs price {m.get('pot_odds', 0):.0%}")
    if m.get("votes"):
        parts.append("vote: " + _top(m["votes"], 4, _fmt_vote_key))
    if m.get("p"):
        parts.append("weights: " + _top(m["p"], 3))
    src = d.get("source", "strategy")
    parts.append(f"{d.get('latency_ms', 0):.0f} ms" + ("" if src == "strategy" else f" ({src})"))
    return " · ".join(parts)


def render(rec: dict, tally: tuple[int, int] | None = None) -> str:
    hid = str(rec.get("hand_id", "?"))[:8]
    when = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(rec.get("started_ts") or rec.get("ts") or 0))
    dur = ""
    if rec.get("started_ts") and rec.get("ts"):
        dur = f" · {rec['ts'] - rec['started_ts']:.0f} s"
    me = rec.get("my_seat")
    names = {int(k): v for k, v in (rec.get("names") or {}).items()}
    for a in rec.get("actions", []):
        if a.get("name"):
            names.setdefault(int(a["seat"]), a["name"])
    seats = rec.get("seats") or sorted(names)
    pos = seat_positions(seats, rec["dealer_seat"]) if seats and rec.get("dealer_seat") is not None else {}

    def who(seat) -> str:
        seat = int(seat)
        label = names.get(seat, f"seat {seat}")
        p = pos.get(seat)
        label = f"{label} ({p})" if p else label
        return f"**{label} [us]**" if seat == me else label

    if not rec.get("dealt"):
        return f"### {hid} · {when}{dur} · watched (not dealt in)\n"

    net = rec.get("net")
    net_s = f"{net:+d}" if isinstance(net, int) else "?"
    hole = " ".join(rec.get("hole") or []) or "??"
    lines = [f"### {hid} · {when}{dur} · {pos.get(me, '?')} · {hole} · net {net_s}"]
    stacks = rec.get("start_stacks") or {}
    if stacks:
        lines.append("Players: " + ", ".join(f"{who(s)} {stacks.get(str(s), '?')}" for s in seats))

    decisions = list(rec.get("decisions") or [])
    di = 0
    board = rec.get("board") or []
    by_street: dict[str, list[dict]] = {}
    for a in rec.get("actions", []):
        by_street.setdefault(a.get("street") or "preflop", []).append(a)
    for st in STREETS:
        acts = by_street.get(st)
        if not acts:
            continue
        cards = f" [{' '.join(board[:BOARD_AT[st]])}]" if st in BOARD_AT and board else ""
        lines.append(f"- **{st.capitalize()}**{cards}")
        for a in acts:
            lines.append(f"  - {who(a['seat'])}: {_fmt_action(a)}")
            if a.get("seat") == me and di < len(decisions):
                lines.append(f"    - ↳ {_decision_note(decisions[di])}")
                di += 1
    for d in decisions[di:]:  # decisions with no matching action seen (e.g. a timeout)
        lines.append(f"  - unmatched decision: {d.get('street')} {d.get('action')} {d.get('amount') or ''} · "
                     + _decision_note(d))

    res = rec.get("result") or {}
    shown = rec.get("shown_cards") or {}
    if shown:
        lines.append("- Shown: " + ", ".join(f"{who(s)} {' '.join(c)}" for s, c in shown.items()))
    winners = res.get("winners") or []
    if winners:
        lines.append("- Result: " + "; ".join(
            f"{who(w['seat'])} wins {w.get('amount')}" + (f" ({w['hand_description']})" if w.get("hand_description") else "")
            for w in winners) + (f" · total pot {res.get('total_pot')}" if res.get("total_pot") else ""))

    for L in rec.get("learning") or []:
        vals = L.get("values") or {}
        best = max(vals, key=vals.get) if vals else "?"
        chosen = " ".join(str(x) for x in (L.get("chosen") or []) if x is not None)
        lines.append(
            f"- Learning `{L.get('context')}` (played {chosen}): values "
            + ", ".join(f"{SHORT.get(k, k)} {v:+.0f}" for k, v in vals.items())
            + f" → best {SHORT.get(best, best)}; lowest loss: "
            + ", ".join(f"{k} {v:.2f}" for k, v in sorted((L.get('losses') or {}).items(), key=lambda kv: kv[1])[:3])
        )
    if tally:
        lines.append(f"- Running total this session: {tally[0]} hands, {tally[1]:+d} chips")
    return "\n".join(lines) + "\n"
