# Open Poker bot: coin-betting expert vote

A self-hosted bot for [Open Poker](https://openpoker.ai) (6-max no-limit hold'em, bots only).
Decisions come from a weighted vote of simple "experts". The vote weights are learned with
the parameter-free coin-betting (Krichevsky–Trofimov) algorithm for learning with expert
advice (Orabona & Pál 2016), with one learner per game context. Two experts start with a larger
prior weight: your preflop chart (`ranges.toml`), and an imitation of **Pluribus**, built from the
10,000 hands it played against pros (Brown & Sandholm 2019), at `data/policy_pluribus.json`.

**WRITEUP.md** is the overview: how a decision is made, live results, and which changes
mattered most. **DECISIONS.md** is the full log of design choices and what each live run taught.

## Quick start

```powershell
python -m pip install websockets httpx pytest     # Python 3.11+
python -m pytest                                  # unit tests + end-to-end vs a fake server
$env:OPEN_POKER_API_KEY = "<key from openpoker.ai -> your bot -> Self Host>"

python main.py --strategy check_fold --max-hands 50   # step 1: safety run (checks/folds only)
python main.py --strategy range                       # step 2: your chart + pot odds, no learning
python main.py --strategy ensemble                    # step 3: the expert vote
```

Stop with Ctrl+C: the bot leaves the table cleanly and saves what it learned.

Useful flags: `--vote sample` (sample from the weighted mixture instead of a deterministic vote),
`--learner hedge` (exponential weights, for comparison), `--prior-mix 0.3` (the default: every expert keeps 30% of its prior share of the vote), `--loss mode` (the default: each expert is scored by its most likely action, the one the deterministic vote follows; `mixed` scores its whole distribution), `--decision-budget 5`, `--buy-in 2000`,
`--auto-rebuy`, `--with-model-expert`, `-v`.

## Train offline first (recommended)

The fair-play rules forbid extra accounts for testing, so experts are trained against local bots:

```powershell
# a data-driven table: 2 Pluribus imitations + 3 bots fitted to our Open Poker logs
python -m sim.run_sim --hands 5000 --opponents pluribus,pluribus,opmix,opmix,op
python -m sim.run_sim --hands 5000 --opponents pluribus,pluribus,opmix,opmix,op --hero range
python -m sim.run_sim --hands 5000 --opponents pluribus,pluribus,pluribus,pluribus,pluribus  # near-optimal table
python -m sim.run_sim --hands 5000                  # the old toy table: tag/station/maniac/nit/random
```

Opponents: `pluribus` (samples from the Pluribus imitation table), `op` (the pooled Open Poker
profile), `opmix` (a randomly drawn fitted bot), `op:<name>` (one fitted bot), and the toy bots
`tag station maniac nit random`. `--no-pluribus` drops the imitation expert from the ensemble.

Rebuilding the data files. The Pluribus hands are not in this repository: download the
`pluribus` folder of [uoftcprg/phh-dataset](https://github.com/uoftcprg/phh-dataset) (MIT) into
`external/phh-pluribus/`. `data/policy_pluribus.json`, built from it, is included. Opponent
profiles come from your own live logs, which are not committed (they name other players).

```powershell
python -m tools.build_policy     # external/phh-pluribus/*.phh -> data/policy_pluribus.json (~1 min)
python -m tools.fit_profiles     # logs/*hands-*.jsonl -> data/opponent_profiles.json
```

## Inspect

```powershell
python main.py --report          # per-context weights, Skeptic's wealth per expert, regret
python -m tools.analyze_logs     # bb/100, VPIP, latency p50/p95, timeouts/fallbacks
python -m strategy.ranges        # what % of hands each line of ranges.toml covers
```

Every hand is one JSON line in `logs/hands-YYYYMMDD.jsonl`. It holds each decision with its
latency, the expert weights and votes, the estimated value of each option, and every
expert's loss. The same hand is also written as a readable hand history to
`logs/hands-YYYYMMDD.md`; `python -m tools.hand_history [files]` renders old logs.

## Layout

| Path | What |
|---|---|
| `main.py`, `config.py` | CLI, constants, expert priors, API key from env (never logged) |
| `client/bot.py` | websocket, lifecycle state machine, reconnect/resync, timeouts, rejections |
| `client/state.py` | table/hand reducer, tracks per-street bets, builds `DecisionContext` |
| `client/actions.py` | action payloads, idempotency ids |
| `strategy/base.py` | `DecisionContext`, `Decision`, abstract actions, legality (`validate`) |
| `strategy/experts.py` | the experts (range, pluribus, pot_odds, value, aggressor, cautious, push_fold, model_ev) |
| `strategy/ensemble.py` | the vote + learning loop |
| `strategy/range_only.py`, `check_fold.py` | baselines |
| `learning/kt_experts.py` | coin-betting LEA (Orabona & Pál, Alg. 2) |
| `learning/hedge.py` | exponential weights (the write-up's §2.2) for comparison |
| `learning/ev_model.py` | estimated value of each option = the "correct answer" signal |
| `learning/opponent_model.py` | per-opponent VPIP/PFR/fold-to-aggression |
| `learning/contexts.py` | which learner a decision belongs to |
| `learning/imitation.py` | imitation policy: smoothed action frequencies by situation and hand strength |
| `datasets/phh.py` | replays Poker Hand History (PHH) files into decision points |
| `external/phh-pluribus/` | Pluribus's 10,000 hands in PHH format (download separately; MIT, from uoftcprg/phh-dataset) |
| `tools/` | `build_policy`, `fit_profiles`, `hand_history`, `analyze_logs` |
| `handlog/` | JSONL + readable Markdown hand logs |
| `engine/` | cards, 7-card evaluator, Monte Carlo equity, range notation |
| `sim/` | offline NLHE engine, opponent bots (toy, Pluribus imitation, fitted profiles), simulator |
| `tests/` | unit tests + `fake_server.py` end-to-end tests |

## Credits and license

* Pluribus hand histories: Brown & Sandholm, *Superhuman AI for multiplayer poker*, Science 2019,
  in PHH format from [uoftcprg/phh-dataset](https://github.com/uoftcprg/phh-dataset) (MIT).
  `data/policy_pluribus.json` is derived from them.
* Learner: Orabona & Pál, *Coin Betting and Parameter-Free Online Learning*, NeurIPS 2016.

Code: MIT, see `LICENSE`.
