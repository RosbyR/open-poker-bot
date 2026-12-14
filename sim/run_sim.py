"""Offline 6-max simulation: train and compare strategies without touching the live server.

  python -m sim.run_sim --hands 2000 --hero ensemble --opponents tag,station,maniac,nit,random
  python -m sim.run_sim --hands 2000 --hero range
  python -m sim.run_sim --hands 5000 --opponents pluribus,pluribus,opmix,opmix,op   # data-driven table

The ensemble's learned weights are saved to --state (default data/sim_learners.json, kept
apart from the live data/learners.json). Copy it over if you want live play to start warm.
"""

from __future__ import annotations

import argparse
import random
import time

import config
from strategy.base import DecisionContext, validate
from strategy.check_fold import CheckFold
from strategy.ensemble import EnsembleStrategy
from strategy.experts import default_experts
from strategy.positions import is_in_position, seat_positions
from strategy.range_only import RangeOnly
from strategy.ranges import RangeChart

from .bots import ImitationBot, Maniac, Nit, ProfileBot, RandomBot, Station
from .engine import HandEngine


def context_for(eng: HandEngine, seat: int, hand_id: str) -> DecisionContext:
    st = eng.seats[seat]
    va = eng.valid_actions(seat)
    call = next((v for v in va if v["action"] == "call"), None)
    active = eng.live()
    opps = [
        {"seat": s, "name": eng.seats[s].name, "stack": eng.seats[s].stack, "preflop_action": eng.preflop_action.get(s)}
        for s in active if s != seat
    ]
    return DecisionContext(
        hand_id=hand_id, hole_cards=eng.hole_cards(seat), board=eng.board_str(), street=eng.street,
        pot=eng.pot, to_call=call["amount"] if call else 0, my_stack=st.stack, my_seat=seat,
        dealer_seat=eng.dealer, players=[], valid_actions=va, big_blind=eng.bb,
        my_street_commit=st.commit, position=seat_positions(eng.order, eng.dealer).get(seat, "?"),
        in_position=is_in_position(seat, active, eng.dealer, eng.order),
        preflop_raises=eng.preflop_raises, active_opponents=opps, history=list(eng.history),
    )


def play(seats: dict[int, tuple[str, object]], hands: int, start_stack: int = 2000, seed: int = 0,
         progress_every: int = 0) -> dict:
    rng = random.Random(seed)
    stacks = {s: start_stack for s in seats}
    net = {s: 0 for s in seats}
    rebuys = {s: 0 for s in seats}
    dealer = min(seats)
    stats = {s: {"hands": 0, "vpip": 0, "pfr": 0, "first_in": 0, "open_limp": 0, "open_raise": 0, "by_pos": {}}
             for s in seats}
    t0 = time.time()
    for h in range(hands):
        for s in seats:
            if stacks[s] < 20:  # bust: rebuy (tracked separately)
                rebuys[s] += 1
                stacks[s] = start_stack
        players = [(s, seats[s][0], stacks[s]) for s in sorted(seats)]
        eng = HandEngine(players, dealer, rng=rng)
        hid = f"sim-{seed}-{h}"
        seen, vol, agg = set(), set(), set()
        while not eng.finished:
            seat = eng.to_act
            ctx = context_for(eng, seat, hid)
            try:
                d = seats[seat][1].decide(ctx)
            except Exception as e:  # pragma: no cover
                print("strategy error", seats[seat][0], e)
                d = CheckFold().decide(ctx)
            d = validate(d, ctx.valid_actions)
            if ctx.street == "preflop":
                st = stats[seat]
                if seat not in seen:
                    seen.add(seat)
                    if ctx.preflop_raises == 0 and ctx.to_call > 0:
                        st["first_in"] += 1
                        st["open_limp"] += d.action == "call"
                        st["open_raise"] += d.action in ("raise", "all_in")
                        bp = st["by_pos"].setdefault(ctx.position, [0, 0])
                        bp[0] += 1
                        bp[1] += d.action in ("raise", "all_in")
                if d.action in ("call", "raise", "all_in"):
                    vol.add(seat)
                if d.action in ("raise", "all_in"):
                    agg.add(seat)
            eng.act(seat, d.action, d.amount)
        res = eng.result
        for s in seen:
            stats[s]["hands"] += 1
            stats[s]["vpip"] += s in vol
            stats[s]["pfr"] += s in agg
        for s in seats:
            net[s] += res["net"][s]
            stacks[s] = eng.seats[s].stack
        rec_base = {"hand_id": hid, "actions": eng.history, "shown_cards": res["shown_cards"]}
        done = set()
        for s, (_, strat) in seats.items():
            if id(strat) not in done:
                strat.on_hand_end({**rec_base, "my_seat": s})
                done.add(id(strat))
        dealer = eng.order[1 % len(eng.order)]
        if progress_every and (h + 1) % progress_every == 0:
            print(f"  {h + 1} hands, {time.time() - t0:.0f}s: " + ", ".join(
                f"{seats[s][0]} {100 * net[s] / 20 / (h + 1):+.1f}" for s in sorted(seats)) + "  (bb/100)")
    return {"net": net, "rebuys": rebuys, "hands": hands, "seconds": time.time() - t0, "stats": stats}


_PROFILES = None


def _profiles(path="data/opponent_profiles.json") -> dict:
    global _PROFILES
    if _PROFILES is None:
        import json
        from pathlib import Path
        _PROFILES = json.loads(Path(path).read_text(encoding="utf-8"))
    return _PROFILES


def make(name: str, chart, rng, state_path: str, mode: str, learner: str, prior_mix: float = 0.0,
         with_pluribus: bool = True, loss: str = "mode"):
    """Opponents: tag (= range), station, maniac, nit, random; pluribus (imitation of Pluribus's
    hands); op (the pooled Open Poker profile), op:<bot name> (one fitted bot), opmix (a fitted
    bot with 15+ observed hands, drawn at random)."""
    if name == "pluribus":
        from strategy.experts import load_policy
        return ImitationBot(load_policy(), rng=rng)
    if name == "op" or name.startswith("op:") or name == "opmix":
        prof = _profiles()
        if name == "op":
            return ProfileBot(prof["pool"], rng=rng, label="op_pool")
        if name == "opmix":
            pool = sorted(n for n, b in prof["bots"].items() if b["hands"] >= 15)
            pick = rng.choice(pool)
            return ProfileBot(prof["bots"][pick], rng=rng, label=f"op:{pick}")
        return ProfileBot(prof["bots"][name[3:]], rng=rng, label=name)
    if name == "ensemble":
        experts = default_experts(chart) if with_pluribus else default_experts(chart, policy=None)
        return EnsembleStrategy(experts, state_path, config.EXPERT_PRIOR, mode=mode,
                                learner=learner, feature_sims=250, value_sims=200, rng=rng, autosave=False,
                                prior_mix=prior_mix, warmup=50, loss=loss)
    if name in ("range", "tag"):
        return RangeOnly(chart, sims=200, rng=rng)
    return {"station": Station, "maniac": Maniac, "nit": Nit, "random": RandomBot}[name](rng=rng) \
        if name != "station" else Station()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--hands", type=int, default=1000)
    p.add_argument("--hero", default="ensemble")
    p.add_argument("--opponents", default="tag,station,maniac,nit,random")
    p.add_argument("--ranges", default="ranges.toml")
    p.add_argument("--state", default="data/sim_learners.json")
    p.add_argument("--vote", choices=["vote", "sample"], default="vote")
    p.add_argument("--learner", choices=["kt", "hedge"], default="kt")
    p.add_argument("--prior-mix", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--no-pluribus", action="store_true", help="ensemble without the Pluribus imitation expert")
    p.add_argument("--loss", choices=["mode", "mixed"], default="mode")
    a = p.parse_args(argv)
    chart = RangeChart.load(a.ranges)
    rng = random.Random(a.seed)
    hero = make(a.hero, chart, rng, a.state, a.vote, a.learner, a.prior_mix, with_pluribus=not a.no_pluribus,
                loss=a.loss)
    seats = {0: ("hero_" + a.hero, hero)}
    for i, n in enumerate(a.opponents.split(","), start=1):
        bot = make(n.strip(), chart, rng, a.state, a.vote, a.learner)
        seats[i] = (f"{getattr(bot, 'name', n) if n.strip() == 'opmix' else n}_{i}", bot)
    print(f"simulating {a.hands} hands: " + ", ".join(v[0] for v in seats.values()))
    out = play(seats, a.hands, seed=a.seed, progress_every=max(1, a.hands // 10))
    print("\nresult (bb/100, rebuys; preflop VPIP/PFR, first-in open-limp/open-raise):")
    for s, (n, _) in seats.items():
        st = out["stats"][s]
        hs, fi = max(1, st["hands"]), max(1, st["first_in"])
        print(f"  {n:16s} {100 * out['net'][s] / 20 / a.hands:+8.1f}   rebuys {out['rebuys'][s]:3d}   "
              f"VPIP {st['vpip'] / hs:4.0%} PFR {st['pfr'] / hs:4.0%}   "
              f"limp {st['open_limp'] / fi:4.0%} open {st['open_raise'] / fi:4.0%}")
    hs = out["stats"][0]["by_pos"]
    print("  hero first-in open by position: " + "  ".join(
        f"{pos} {hs[pos][1] / max(1, hs[pos][0]):.0%}" for pos in ("UTG", "HJ", "CO", "BTN", "SB") if pos in hs))
    if isinstance(hero, EnsembleStrategy):
        hero.save()
        print("\nlearned weights (per context):")
        print(hero.report())
    print(f"\n{out['seconds']:.0f}s")


if __name__ == "__main__":
    main()
