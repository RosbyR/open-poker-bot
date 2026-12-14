"""Open Poker bot entry point.

  python main.py --strategy check_fold          # safety run: proves the plumbing, can't lose much
  python main.py --strategy range               # your chart preflop + pot odds postflop
  python main.py --strategy ensemble            # coin-betting expert vote (the real thing)
  python main.py --report                       # print learned weights / Skeptic wealth and exit

The API key comes from the OPEN_POKER_API_KEY environment variable.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

import config
from client.bot import AuthFailed, Bot
from client.rest import RestClient
from handlog.hand_logger import HandLogger
from strategy.check_fold import CheckFold
from strategy.ensemble import EnsembleStrategy
from strategy.experts import ModelEVExpert, default_experts
from strategy.range_only import RangeOnly
from strategy.ranges import RangeChart


def build_strategy(args):
    if args.strategy == "check_fold":
        return CheckFold()
    chart = RangeChart.load(args.ranges)
    if args.strategy == "range":
        return RangeOnly(chart)
    experts = default_experts(chart, policy=None) if args.no_pluribus else default_experts(chart)
    ens = EnsembleStrategy(
        experts, state_path=str(Path(args.data_dir) / "learners.json"), prior=config.EXPERT_PRIOR,
        mode=args.vote, learner=args.learner, prior_mix=args.prior_mix, warmup=args.warmup, loss=args.loss,
    )
    if args.with_model_expert:
        ens.experts.append(ModelEVExpert(ens.value_model, lambda ctx, f: (ens.snapshot(ctx, f), ens.options(ctx))))
    return ens


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Open Poker bot")
    p.add_argument("--strategy", choices=["check_fold", "range", "ensemble"], default="check_fold")
    p.add_argument("--buy-in", type=int, default=config.DEFAULT_BUY_IN)
    p.add_argument("--decision-budget", type=float, default=config.DECISION_BUDGET_S)
    p.add_argument("--log-dir", default="logs")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--ranges", default="ranges.toml")
    p.add_argument("--vote", choices=["vote", "sample"], default="vote",
                   help="vote = play the top-weighted action; sample = draw from the weighted mixture")
    p.add_argument("--learner", choices=["kt", "hedge"], default="kt")
    p.add_argument("--prior-mix", type=float, default=0.3,
                   help="lambda: always give each expert at least lambda*prior of the vote (0 = pure KT)")
    p.add_argument("--warmup", type=int, default=50,
                   help="per context, vote mostly by the prior for the first N updates (0 = off)")
    p.add_argument("--loss", choices=["mode", "mixed"], default="mode",
                   help="score each expert by its most likely action (mode) or its whole distribution (mixed)")
    p.add_argument("--no-pluribus", action="store_true", help="leave out the Pluribus imitation expert")
    p.add_argument("--with-model-expert", action="store_true", help="add the model_ev expert (see DECISIONS.md)")
    p.add_argument("--auto-rebuy", action="store_true")
    p.add_argument("--max-hands", type=int, default=None, help="leave the table after this many hands")
    p.add_argument("--trace", default=None, help="append every received server message to this file (debugging)")
    p.add_argument("--url", default=config.WS_URL)
    p.add_argument("--no-rest", action="store_true", help="skip the active-game REST lookup (tests)")
    p.add_argument("--report", action="store_true", help="print the learned weights and exit")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.report:
        chart = RangeChart.load(args.ranges)
        ens = EnsembleStrategy(default_experts(chart), str(Path(args.data_dir) / "learners.json"), config.EXPERT_PRIOR)
        for lk in ens._saved_contexts:
            kind, key = lk.split(":", 1)
            names = ens._saved_contexts[lk]["names"]
            ens._learner(key, names)
        sim = Path(args.data_dir) / "sim_learners.json"
        hint = f" (simulator state exists: python main.py --report --data-dir <dir with it as learners.json>, or see {sim})" \
            if sim.exists() else ""
        print(ens.report() or f"no live learning state yet{hint}")
        return 0

    key = config.api_key()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for h in logging.getLogger().handlers:
        h.addFilter(config.RedactFilter(key))
    strategy = build_strategy(args)
    bot = Bot(
        api_key=key, strategy=strategy, hand_logger=HandLogger(args.log_dir), ws_url=args.url,
        rest=None if args.no_rest else RestClient(config.REST_BASE, key), buy_in=args.buy_in,
        decision_budget=args.decision_budget, auto_rebuy=args.auto_rebuy, max_hands=args.max_hands,
        trace_path=args.trace,
    )
    try:
        asyncio.run(bot.run())
    except AuthFailed:
        return 2
    except KeyboardInterrupt:
        pass
    finally:
        if hasattr(strategy, "save"):
            strategy.save()
    logging.getLogger("bot").info("stats: %s", bot.stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
