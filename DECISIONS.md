# Design decisions (built 2026-12-11 while you were away)

Each entry: what I chose, why, and how to change it. **Items marked ❓ need your call.**

---

## 1. How I read your answers

| You said | I built | |
|---|---|---|
| "Base it off that paper" | Coin-betting learning with expert advice, Orabona & Pál 2016 **Algorithm 2** (KT potential): `learning/kt_experts.py`. Hedge (your write-up §2.2) is kept as `--learner hedge` for comparison. | |
| "Set the range as a standard poker betting range" (2026-12-11) | `ranges.toml` holds a **standard 6-max, 100bb chart**: raise first in UTG 18%, HJ 24%, CO 33%, BTN 48%, SB 38%; position-dependent flat/3-bet ranges with a wide BB defence; 4-bet KK+/AK. `python -m strategy.ranges` prints the coverage. **2026-12-13:** "the preflop range is way too tight given how most of the other bots play" → widened for the pool (UTG 24%, HJ 32%, CO 39%, BTN 54%, SB 43%); the standard chart is kept as `ranges_standard.toml`. See §4. | ✅ |
| "The range is suggested" | The range is **one expert in the vote**, with prior weight π = 3 (the others get 1). Not a hard gate. **KT with prior mixing** (`p' = 0.7·p + 0.3·π`), as you chose on 2026-12-11 (§3). | ✅ |
| "Use estimated value" | Expert loss = how far its advice falls short of the best option, measured by a value model **after the hand** (§4). | |
| "Separate weights per counter" | **Per context**, as you confirmed: one independent learner per (street, position, situation), 18 in total (§6). | ✅ |
| "7: yes for voting" | **Deterministic weighted vote**, as you confirmed (`--vote vote`, the default). Sampling from the mixture is still available as `--vote sample`. | ✅ |
| Solo, Python | Python 3.11; no collaborator docs. | |

---

## 2. The learner: KT coin betting for expert advice

Per context, each expert *i* has a KT bettor whose "coin" is the instantaneous regret
`g_i = <l, p> - l_i` (how much better expert *i* did than the vote):

```
Wealth_i = 1 + Σ g̃_i·w_i            (Skeptic's capital on "the vote has regret vs expert i")
w_i      = (Σ g̃_i / t) · Wealth_i     (KT bet: fraction β = average coin)
p_i      ∝ π_i · max(w_i, 0)          (fall back to the prior π if all bets are ≤ 0)
g̃_i      = g_i if w_i > 0 else max(g_i, 0)
```

* **No learning rate**, and the bound holds at every T, so no doubling trick is needed. That's the problem your write-up's §2.1.1 got stuck on.
* **Skeptic's wealth is logged** per expert (`python main.py --report`). If one expert's wealth keeps growing, that expert is beating the vote, which is exactly the forcing-strategy reading from your write-up.
* **Delayed feedback:** losses only exist when the hand ends. `predict()` returns the bets it used, and `update()` takes them back, so several decisions in one hand can share a state.
* Checked in `tests/test_learning.py`: it finds the best expert, regret stays under √(T ln N), and wealth never goes negative against an adversary.

## 3. ✅ "The range is a suggestion": how the prior really behaves

In Algorithm 2, `p_i ∝ π_i·[w_i]_+`. A bigger prior **only scales an expert's weight while its
KT bet is positive**. Whenever the range expert has done slightly worse than the vote, its bet is
≤ 0 and its vote weight is exactly 0, however large π is. The prior also decides the fallback when
every bet is ≤ 0 (that's what you see before any data), and it enters the regret bound through
KL(u‖π).

In the short simulations the range expert sometimes got weight 0 preflop. If you want the chart to keep a guaranteed voice, here are the options:

* (a) mix with the prior: `p' = (1-λ)·p + λ·π`. The bound gains at most an additive λT term.
* (b) treat the range as a hard gate preflop: out-of-range hands fold, and experts only vote on in-range hands.
* (c) keep it pure and let the data decide.

**Decision (2026-12-11): (a), λ = 0.3 (the default `--prior-mix 0.3`; `--prior-mix 0` gives pure KT).**
Why it was needed: in the first live ensemble run (30 hands), KT put all the weight on one expert
after 2–3 hands in several contexts. Early on, `w_i` is positive or not depending only on the *sign*
of the expert's cumulative regret, not its size, so p behaves like a hard switch even while
Skeptic's wealth is still 1.000 ± 0.01. With the range at weight 0, the bot called a raise with 52o
from the big blind and folded QQ to a squeeze by 0.46 to 0.45. With λ = 0.3 the chart always keeps
at least 0.3·3/8 ≈ 11% of the vote, and every other expert keeps at least 3.75%.

* **The mixed p is used only for voting.** The learner is updated with its own p (the KT
  reduction needs `Σ p̂_i g̃_i ≤ 0` for the p it computed). The first version updated it with the
  mixed p, which was a bug; it's fixed, with a regression test.
* Regret of the vote against expert *i*: `(1-λ)·R_KT(i) + λ·(L_π − L_i)`, i.e. the KT bound plus
  at most λT. That's the price of never fully trusting the data.
* λ = 0.3 was picked from simulations, 3,000 hands × 2 seeds, fresh learners, bb/100 against the
  soft sim table (only the ranking means anything):

  | λ | 0 (pure KT) | 0.15 | **0.3** | 0.5 | 1.0 (prior only) | range-only bot |
  |---|---|---|---|---|---|---|
  | seed 21 | +5419 | +8197 | **+9172** | +6458 | +5031 | +237 |
  | seed 22 | +3052 | +3662 | **+7158** | +4416 | +2537 | +4743 |

  An interior λ beats both extremes, the learner alone (0) and the prior alone (1.0), on both seeds.

## 4. ✅ What "correct" means: the estimated-value loss

At each decision I save a snapshot: cards, pot, price to call, stacks, opponents' preflop-implied ranges, and the concrete action each abstract action maps to. **At hand end** each option is valued relative to folding (= 0):

* check: `eq·pot`; call: `eq·(pot+c) − c`
* bet/raise: fold equity `Π_j f_j` from each opponent's **learned** fold-to-aggression rate, shrunk (8 pseudo-observations) toward the prior `min(0.75, 0.8·α)`, where `α = B/(pot+to_call+B)` is the balanced (MDF) rate. If called (by the stickiest opponent), equity is computed against that opponent's **continuing range**: the top `1−f` of its range, ranked preflop by hand class and postflop by made-hand strength on this board.
* **Hindsight:** any cards shown at showdown replace that opponent's range, and the opponent model has already absorbed the hand.
* Losses are normalised per decision to [0, 1]: `(best − option)/(best − worst)`. An expert's loss is the loss of its **most likely action** (`--loss mode`, the default since 2026-12-13; ties share it). Before that it was the expectation over the expert's whole distribution (`--loss mixed`). See "Scoring the action the vote follows" below.

**Caveat you should know about:** in hands with no showdown, the grader is just a model that uses information available at decision time. An expert that played "argmax of the model" would win by construction. That expert exists (`model_ev`) but is **off by default** (`--with-model-expert`). So:
* the real new information is in **showdown hands** (true cards) and in **opponent fold rates** that keep updating;
* the grader is one step deep (no future betting is modelled), the postflop continuing range ranks made hands only (draws count as weak), a single caller is assumed, and the fold rate is pooled over bet sizes.

**Fixes to the grader (2026-12-11), after the first live ensemble run.** The grader rated betting
far above checking or calling: all-in 509 vs call −25 with QQ facing a squeeze, and all-in 132 vs
check 54 on a turn. That pushed weight toward the `aggressor` expert. There were three causes:

1. **Contaminated fold rates (a bug).** Every preflop fold to the big blind counted as "folding to
   aggression", so tight bots looked like they fold 60–74% to any bet. Actions now carry
   `facing_aggr` (facing a voluntary bet or raise; preflop that means after a raise), and only
   those count. Old log records without the flag are counted postflop only.
2. **Uncapped balanced fold rate.** `α → 1` as the bet grows, so a shove of 7× the pot "won" ~85%
   of the time. Now the prior is `min(0.75, 0.8·α)`: opponents fold somewhat less than balanced
   play would, and never more than 3/4 of the time a priori.
3. **A board-blind calling range.** "When called" used the top of the *preflop* ranking, so on
   A-7-2-9 a caller could hold 88. Now the caller continues with the combos that are strongest
   on this board.

The effect on test spots (turn, pot 200, 1,500 behind, one caller from a 35% range):

| hand | check | pot-size bet | all-in |
|---|---|---|---|
| QJ (air) | 33 | −29 | −300 |
| KK (overpair, ace on board) | 112 | 68 | −259 |
| 77 (set) | 193 | 307 | 571 |
| AK (top pair, top kicker) | 172 | 243 | 330 |

Bluffs now lose, and overpairs prefer pot control. A strong top pair still prefers the shove: that
is the remaining one-step optimism, since a smaller bet's value on later streets isn't counted.
Tests: `tests/test_learning.py`.

**Scoring the action the vote follows (2026-12-13).** You noticed lots of limping and a preflop
game far tighter than the bots we play. The logs agreed. Live runs 4–6 had VPIP 18–26% and PFR
4–9%, with 31 open-limps in run 4 and SB completes with 7-2o and 3-4o. The pool plays 42% / 19%.
The grader was not the cause: it rated opening A5o HJ at +139, QJo HJ at +80, and in the SB
2-4s +17 against +3.6 for a limp. The weights were. In every preflop context KT gave the
`aggressor` 100%, then the vote followed its majority action:

* Its unopened advice is "fold 70% / raise 30%" below the price, and "passive" above it. Scored
  on the whole distribution, the 30% raise earned credit whenever opening was right (loss 0.8
  against the chart's 1.0). The same raise with junk cost almost nothing, because normalising by
  the spread to a −1,800 all-in squeezes fold-vs-raise differences to ~0.01. So it was the only
  expert with positive regret (wealth ~1.03 against ~0.99), and KT puts all weight on the experts
  with positive wealth.
* The vote is deterministic, so that expert acted through its majority action: fold, or a
  "passive" that became a limp in the SB (elsewhere the old no-limp filter made it a fold).

Changes:
1. `--loss mode`: an expert is scored by the action it pushes the vote toward
   (`learning/ev_model.modal_loss`). This makes learning consistent with the deterministic vote.
   Single-action experts (the chart, pot-odds) score the same as before.
2. Raise or fold, never limp: in an unopened pot an equity expert's "passive" becomes a small
   open (`raise_half`, 2.25 bb) instead of a fold, in every position. In the SB the hand must also
   beat the price any other opener faces (equity 0.4), because completing costs half a blind and
   nearly every hand beats that (the sim opened 88% of SB hands without this).
3. A wider chart for this pool (`ranges.toml`; the standard one is kept as `ranges_standard.toml`):
   open UTG 24%, HJ 32%, CO 39%, BTN 54%, SB 43%, with wider flats, BB defence and value 3-bets.
4. The preflop learner contexts restart from the prior. Postflop contexts and the opponent
   models are kept.

Sim (live-like table: 4 fitted Open Poker bots + the pool bot, 2,000 hands, fresh weights):

| | VPIP | PFR | open-limp | first-in open |
|---|---|---|---|---|
| before | 10% | 3% | 6% | 5% |
| after (3 seeds) | 25–29% | 18–20% | 0% | 35–40% (UTG 30–39, HJ 30–40, CO 35–40, BTN 43–54, SB 28–34) |

The `aggressor` still wins the preflop contexts under the new loss, but now because the grader
prefers its "open whenever equity beats the price" play, not because it hedges. Its regret lead
over the chart dropped by about half. bb/100 moved by ±700 between seeds, because the fitted
bots spew far more than the live ones (80–160 rebuys per 2,000 hands), so the sim can't rank
these variants on chips. The open question is UTG: at 30–39% it's loose. The grader models
everyone still to act as one representative caller, which underrates how often a UTG open ends
up multiway.

**Hindsight made shown hands call everything (fixed 2026-12-13).** When cards were shown at
showdown, the grader put the real hand in place of the opponent's range. For a bet or raise it
then assumed that hand *calls*. A 100 bb preflop shove with K7o from UTG scored +808 because an
opponent later showed 6-4o, and 3-9o from UTG scored +645. Preflop shoves rated profitable
33% of the time in hands with shown cards against 16% without, and "raise" was the grader's best
preflop option in 133 of 198 run-7 decisions. That bias rewards whichever expert raises most.

Now a known hand calls only if it's in the part of its range that continues against the bet:
* preflop: its hand class is in the top `range × (1 − fold)`;
* postflop: it's at least as strong on the board as the weakest hand in the continuing range.
  It's a strength comparison, so a hand outside the range we assumed (T8o with the nut
  straight) still calls.
Otherwise it folds. Test: `test_grader_shown_hand_calls_only_if_it_would_continue`. Hand records
don't keep the grader's snapshot, so past hands can't be regraded; the fix applies from run 9.

`python -m tools.compare_runs <jsonl files>` compares runs on chips (with a 95% interval),
preflop style and decision quality (best-move rate and regret at the fold / call / raise level).

Alternatives if you'd rather: (i) grade only showdown decisions (less biased but fewer data points and a selection bias); (ii) add a realised fold signal for the action actually taken; (iii) all-in-adjusted chip results (a bandit setting, so EXP3-style).

## 5. Experts (`strategy/experts.py`)

Each outputs a distribution over **abstract actions**: fold, passive (check/call), raise_half, raise_pot, all_in.

| Expert | Style |
|---|---|
| `range` | your chart, preflop only (open / call / 3-bet / call a 3-bet / 4-bet) |
| `pot_odds` | calls when equity beats the price; raises only clear favourites; never bluffs |
| `value` | tight-aggressive; pot-size bets with strong hands |
| `aggressor` | loose-aggressive; bets when checked to; some bluff-raises |
| `cautious` | pot control; checks most hands; needs a margin to call |
| `push_fold` | shove or fold once stack-to-pot ≤ 3 |
| `model_ev` (off) | argmax of the value model at decision time, as a ceiling (§4) |

Sizing uses the pot-size formula on the raise-to total: `raise_to = current_bet + f·(pot + to_call)`.
Preflop from the button that gives 2.25bb (half pot) or 3.5bb (pot).

Equity uses the experts' shared features: Monte Carlo against each opponent's preflop-implied range
(raised → top 15%, called → top 35%, otherwise any two cards, ordered by the Chen formula).
"Strength" is heads-up equity against the tightest active range.

## 6. Contexts (`learning/contexts.py`)

* preflop: {in position, out of position} × {unopened, vs_raise, vs_3bet}
* flop/turn/river: {in position, out of position} × {unopened, facing a bet}

That makes 18 learners. Preflop uses the raise count rather than `to_call`, because the big blind alone makes every first-in spot "facing" 20 chips. Changing the scheme just starts fresh learners next to the saved ones.

## 7. Voting

`--vote vote` (default) is a **two-stage** weighted vote: first fold vs check/call vs bet/raise, then the most-voted size within the winning group. A one-stage vote let raise sizes split the raise vote: 59% wanted to raise, but a 41% "call" bloc won (a test caught this).
Note that the regret guarantee is for the **mixture** (`--vote sample`). The deterministic vote is the usual weighted-majority approximation, and it's also more predictable to opponents.

## 8. Protocol choices (checked against the live docs on 2026-12-11)

* `your_turn.players` has only seat/name/stack, and blinds are not `player_action` events. So **per-street bets are tracked locally**: blinds are posted from the button at `hand_start`, then each action adds `contribution_delta`, else `stack_before−stack_after`, else the stack drop. Raise amounts are always clamped to the live `valid_actions`, so an error here can only change a raise size slightly; it can never make an action illegal.
* Assumed: `pot` includes current-street bets (it matches the docs' example, pot = 30 at the start of preflop); seats go clockwise in increasing number; `community_cards` may be the full board or just the new cards (both are handled).
* `validate()` turns a fold into a check when checking is free, never auto-calls, sends no amount for call/check/fold/all-in, and always sends integer raise-to totals.
* 5 s decision budget, then check/fold. A decision for an older `your_turn` is never sent; on reconnect, any decision in progress is cancelled.
* Warm reconnect → `resync_request`; cold start → `GET /api/me/active-game`; `already_seated` → resync. `join_lobby` is de-duplicated within 5 s; `set_auto_rebuy` is sent after `join_lobby`.
* Auto-rebuy is **off** by default (`--auto-rebuy` to turn it on). Rebuys need a verified email.
* Ctrl+C sends `leave_table`, waits up to 10 s for confirmation, then saves the learners.

## 8b. What the first live runs taught us (2026-12-11)

Verified live: auth, lobby, seating, legal actions (0 rejections across 23 actions), cold-start
recovery through `active-game` + resync, the leave flow, and chip accounting. The logged result
matches the server's final stacks in 10/10 hands. Server behaviour the docs didn't spell out,
now handled and covered by regression tests:
* **A `table_state` snapshot follows every event**, including one with street `idle` just before `hand_result`. My first version treated `idle` as "no hand", which wiped each hand's history before it could be logged or learned from. Now snapshots only refresh the hand (bets, folds, stacks, who's dealt in) and never end it.
* **The public `hand_start` carries `players`** (everyone dealt in, pre-blind stacks). It's now the source of seating and positions.
* **The resync replay holds ~500 events**: older hands, their `hand_result`s, and *every seat's* private `hand_start` (each with that seat's number). Only the current hand's public events are replayed now, and our seat comes from `snapshot.hero` first.
* **`leave_table` mid-hand returns `leave_pending`**, and you're removed when the hand ends. The bot now waits up to 180 s for that (Ctrl+C still waits only 10 s).
* `action_request` broadcasts exist and are ignored. `pot` includes current-street bets, `contribution_delta` is always present, and `amount_mode` is `to_total` for raises and `incremental` otherwise.
* `--max-hands` counts only hands we were dealt into, and logs mark each hand `dealt: true/false`.
* **An action that closes a street is labelled with the *next* street** (`"flop"` for the call
  that ends preflop, `"showdown"` for the fold that ends the hand), and `community_cards` comes
  after it. I had trusted that label, so closing actions were booked on the wrong street. The
  hand-ending fold, the key fold-to-aggression event, counted as "not facing a bet", which
  biased learned fold rates down. Now every action belongs to the street being tracked, only
  `community_cards` or a snapshot moves the street, and "facing" comes from the server's
  `to_call_before`. The simulator and fake server now label actions the same way.
* **Speed is the server's pacing, not the bot.** In the 30-hand ensemble run, every player's turn
  came about 3.0 s after the previous action, and there were about 5 s between hands. Our side, from
  `your_turn` to the server's ack, took a median of 0.066 s (max 0.28 s). A median hand takes 20 s,
  so one table gives about 110 hands per hour. The rules allow one table per bot (Pro: up to 5 bots,
  never at the same table). The fast way to learn is offline: the simulator runs about 30 hands per second.

* **Busting with chips left in the balance.** The spec says to send `rebuy` after `busted`, but a
  rebuy is only allowed when the balance is under 1,000. With ~3,000 left the server answers
  `cannot_rebuy` ("you still have chips"), and the bot sat idle off-table. Now `cannot_rebuy`
  means "sit down again": `join_lobby`, which buys in from the balance.
* **Table closed → `already_seated`.** When a table closes for lack of players, our immediate
  `join_lobby` can arrive before the server has removed us, so we get `already_seated`. The
  resync path recovers within 0.2 s; it's harmless.

**Live run 2 (2026-12-11), stopped after 23 hands to fix two strategy flaws:**
* **AQs folded first-in from the cutoff.** Preflop, every player still to act was counted as
  calling with any two cards, so AQs had "40% equity vs a 40% price" and the equity experts folded
  it (the vote went 0.55 to 0.41). Preflop equity is now computed against the players who entered
  the pot, with their implied ranges, plus **one representative caller (top 35%)** for everyone
  still to act (`strategy/features.equity_field`; the grader does the same). AQs first-in: 40% → 63%.
* **Deep-stack shoves still topped the grader** (flop, bottom two pair: all-in +799 vs pot +201).
  With SPR > 3, the pot-size bet is now credited with max(itself, all-in): it keeps the option to
  get the rest in on a later street, which a one-step model can't see. Bluff shoves still lose.
* The bust itself was a bad beat, not a bug. With 93s on Q-9-3, the stacks went in on the turn
  against QTo at ~85%, and the 5 on the river counterfeited our two pair.
* The learner weights from those 23 hands are archived in `data/learners-run2-23hands-20261211.json`
  and reset. Opponent stats are kept (they were counted correctly in that run).

**Live run 3 (2026-12-11), 102 hands, −2,120 chips, stopped to fix three leaks:**
* **Bug: another player's all-in counted as 0 chips.** The server's `player_action` for an
  opponent's all-in came with `contribution_delta: 0` and `stack_before == stack_after` (the
  pre-action values). The re-raise was missed, so the hand was filed as `vs_raise`, not
  `vs_3bet`, and we called a 372-chip shove with 87o (18% equity, 44% price). Fix: an `all_in` is
  always the whole remaining stack.
* **Equity ignored postflop action.** It was always computed against the opponent's *preflop*
  range, so KJ called a river raise on a board where the flush just came in "at 80%", 88 called
  two raises on an ace "at 38–45%", and AQ called down with ace high. Those three hands lost
  3,400 chips. Fix: each postflop bet or raise keeps the top 55% of the opponent's range, ranked
  by made-hand strength on this board, and each call keeps 80%. A quarter of the narrowed range
  is the weakest hands (bluffs), so we don't fold to every aggressive bot
  (`learning/ev_model.narrowed_range`; the grader uses the same ranges). On those spots: 88 vs
  two raises 38% → 24% (fold), AQ 43% → 23% (fold), KJ 80% → 46% (still a call at a 22% price),
  a set 96% → 95%.
* **KT still crowned one expert after a few hands.** Even with λ = 0.3, push_fold had 76% of
  the vote in `turn|OOP|facing` and shoved A-high into 77 (the bust). Fix: a **warm-up**,
  `λ_t = max(0.3, 1 − t/50)` per context, so a context votes mostly by the prior until it has
  data and reaches the steady 0.3 mix after 50 updates. This is still "KT with the prior"; the
  prior just gets more say while there's no evidence. `--warmup 0` turns it off.
* Run 4 started with these fixes **and the Pluribus expert** (§12). Without new data, the
  warm-up makes the early vote mostly the prior: range + Pluribus at 3 each, the rest at 1.
  Learner weights were reset again (run 3's are in `data/learners-run3-102hands-20261211.json`);
  the opponent stats are kept.

**Live run 4 (2026-12-11), 262 dealt hands, −1,740 chips (−32.5 bb/100), with the Pluribus expert.**
No bugs this time, and a few big pots dominate: +3,284 (flopped flush), −3,427 (two pair vs a
better two pair), −1,473 (the bust). Behind them was one structural preflop leak:
* **Equity experts open-limped.** Preflop, in an unopened pot, "call the big blind" looked to the
  postflop-style experts like a cheap call, so they limped whenever equity beat that price. The
  aggressor learned 0.69–0.89 of the weight in `preflop|OOP|unopened` and limped Q9o from the HJ,
  then called a raise 4-way out of position and lost 1,473. Fix: outside the SB, an equity
  expert's limp becomes a fold (`strategy/experts.no_open_limp`). The chart and Pluribus keep
  their own preflop play.
* **Preflop calls ignored equity realization.** Facing a raise, the price is now divided by 0.85
  (in position) or 0.7 (out of position) before experts compare equity with it.
* In the simulator after these fixes (same seeds): +1,094 / +494 / +192 bb/100 (before:
  +457 / +9 / +578), and +39 vs 5 Pluribus bots. That's noise-level, but no worse.
* Run 5 continues with these fixes and the two below, **keeping** run 4's learned weights (they
  were learned with correct features), for the remaining 238 hands of the 500.

**Also in run 5** (they were waiting for a restart):
* A raise that would leave less than half the resulting pot behind becomes all-in
  (`strategy/base.SHOVE_STUB`). Live run 4 raised to 1,558 and left 99 behind.
* After `table_closed`, rejoin after a 1 s pause. Joining at once raced the server every time
  (`already_seated`, then `not_at_table`) before landing in the lobby anyway.

**Interruptions in run 5 (2026-12-11/12).**
* Run 5 stopped after 101 hands (+2,891 chips, +143 bb/100, 0 timeouts) when Windows Update
  restarted the PC at 23:59. The bot was not at fault. Set active hours, pause updates, or use an
  always-on machine for long runs. `data/learners.json` survived intact.
* At restart, Open Poker's API was down: the website loaded, but every `/api/...` endpoint returned
  500, even ones that need no login. The WebSocket accepted the handshake, then dropped the socket
  with no close frame.
* That outage exposed a bug in our client: it reset its reconnect backoff on every successful
  handshake, so it retried every ~1.5 s. Now the backoff resets only after the server's
  `connected` message (`Bot.session_ok`). Otherwise it doubles up to 30 s.
* The connection-lost log line now includes the close code and reason, or "(no close frame)".
  Regression test: `test_backoff_grows_when_the_server_drops_every_connection`.

**The 500-hand acceptance run is done (2026-12-13).** Runs 4–6 dealt 500 hands with
**0 timeouts, 0 rejected actions and 0 fallbacks**. Latency was p50 15–16 ms, max 63 ms, against
the server's ~3 s turn clock. The only warnings were `already_seated` rejoin races in run 4
(fixed in run 5) and the reboot's dropped connection.

| run | dealt | chips | bb/100 |
|---|---|---|---|
| 4 | 265 | −1,740 | −32.8 |
| 5 | 101 | +2,891 | +143.1 |
| 6 | 134 | +2,793 | +104.2 |
| **total** | **500** | **+3,944** | **+39.4** |

500 hands is far too few to tell skill from luck at these stakes: the standard error is roughly
±100 bb/100. The learned weights went into `data/learners-run6-500hands-20261213.json`. Then the
preflop contexts were reset for run 7 (see §4, "Scoring the action the vote follows").

**Run 7 (2026-12-13, 200 hands): raise-or-fold, wider chart, `--loss mode`, fresh preflop weights.**
0 timeouts, 0 rejections, 0 fallbacks; latency p50 15 ms, max 32 ms. +10,359 chips (+259 bb/100),
mostly from a few big pots (two full houses, K-Q two pair), so it says little about skill.

| run | VPIP | PFR | first-in open-limp | first-in open | UTG | HJ | CO | BTN | SB |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 26% | 4% | 24% | 6% | 0/39 | 2/33 | 2/35 | 4/16 | 0/6 |
| 6 | 17% | 7% | 7% | 9% | 0/15 | 1/19 | 1/17 | 4/14 | 0/5 |
| 7 | 26% | 16% | **0%** | 26% | 2/21 | 5/23 | 9/27 | 5/15 | 4/11 |

Live, the learner went the other way from the sim. Under the new loss it trusts the chart and
Pluribus preflop: IP unopened → range, IP vs raise → Pluribus, OOP unopened → Pluribus 0.49,
OOP vs raise → range. The aggressor got nothing. We're still tighter than the chart (BTN opened
5/15 against the chart's 54%; UTG 2/21) and than the pool (42/19). The warm-up vote and Pluribus,
which opens tighter than our widened chart, account for part of the gap.

**Run 8 (2026-12-13, 200 hands, same setup as run 7).** 0 timeouts, 0 rejections, 0 fallbacks.
+6,097 chips (+152 ± 233 bb/100). VPIP 36%, PFR 24%, 0 limps, first-in opens 42%: UTG 12/30,
HJ 10/28, CO 8/19, BTN 8/14, SB 3/6. That's close to the pool's 42/19, but 40% from UTG is
loose. After the warm-up the `aggressor` got 100% of both unopened contexts back. That fits the
grader's hindsight bias (fixed after this run), which rewarded raising.

| setup | hands | bb/100 (95% interval) | best-move rate | regret per decision |
|---|---|---|---|---|
| old (runs 4–6) | 500 | +39 ± 123 | 35–48% | 4.9–7.2 bb |
| new (runs 7–8) | 400 | +206 ± 181 | 40–43% | 4.7–4.8 bb |

The difference is +166 ± 219 bb/100: in the right direction, but not significant yet.
The preflop contexts were reset again for run 9, the first run with the fixed grader.

**Run 9 notes (2026-12-13).**
* **Hand logs roll over at midnight UTC.** That's 17:00 local, so run 9 is split across
  `hands-20261213.*` (its first 7 hands) and `hands-20261214.*`.
* **Rebuys now need you off the table.** At hand 86 we lost a full stack (Q7 of diamonds called
  down on a missed flush draw). The bot sent `rebuy` as before, and the server answered
  `rebuy_off_table_only` ("Rebuy is only available after you leave the table"). The bot had no
  handler for that and sat idle. Now it sends `leave_table`, waits 2 s and rejoins the lobby,
  which buys in from the balance. If the balance is too low, the existing
  `insufficient_funds` → `rebuy` → rejoin path runs, now off the table. Test:
  `test_rebuy_refused_at_the_table_leaves_then_rejoins`. The bot was restarted for the
  remaining 114 hands (`logs/live_ensemble9b.txt`) and sat down at a fresh table within a second.
* **Calling off with one pair in raised multiway pots (fix ready for run 10).** At 18:39 we
  busted again: K7s called a raise out of position, led the flop, called a check-raise, led the
  turn for 518 and called a 2,220 shove. The opponents held 4-4 (a set) and 8-8. The bot saw
  34% equity against a 24% price, because each postflop bet or raise kept 55% of a range, a
  quarter of it bluffs, whatever its size and however much it had been raised.
  Now (`learning/ev_model._postflop_read`):
  * a bet made first keeps 65% / 50% / 35% of the range for up to half pot / up to pot / an
    overbet or shove;
  * a raise over a bet keeps 35%, or 25% if it's all-in, and the bluff share drops to 10%.
  Replayed: that call's equity goes from 0.34 to 0.11, so it folds. The Q7 flush-draw call in the
  first bust still gets 0.20 against a 0.16 price, a real draw at the right price. Sim
  (3 seeds × 2,000 hands): preflop unchanged, 0–3 rebuys per run (was 1–6).
  Test: `test_raises_over_a_bet_narrow_harder_than_bets`.

**Run 9 result (first run with the fixed grader, 200 hands).** 0 timeouts, 0 rejections,
0 fallbacks. −1,991 chips (−50 ± 190 bb/100). The two busts alone cost 3,644: the K7s call-off,
now fixed, and the Q7 flush draw. Decision quality was the best so far: regret 2.6 bb per
decision (preflop 1.5 bb, best move 52%), and river regret fell from 13–18 to 3.1 bb.

Early position tightened, as hoped. UTG opened 7/30 (23%, matching the chart's 24%; run 8 was
40%). HJ 14/28, CO 10/25, BTN 6/13. In position the learner now trusts the chart and Pluribus
(range 0.52, Pluribus 0.37; Pluribus 1.00 facing a raise). Out of position first in, the
`aggressor` is still at 1.00.

Old setup (runs 4–6, 500 hands): +39 ± 123 bb/100. New setup (runs 7–9, 600 hands):
+121 ± 137. Still ahead, still not significant.

**Run 10 note: shoves went through the flat-call list (fix ready for run 11).** Seven minutes
into run 10, an opponent shoved 6,302 preflop and we called our 2,930 with JJ into AK and lost
(43% equity against a 45% price, a near coin flip). That call is defensible against a loose
shover. The chart behind it wasn't: an all-in counted as "facing one raise", so the flat-call
list applied, and it starts at JJ-22. Now a preflop raise that costs ≥40% of our stack is played
as a shove: four_bet hands (QQ+, AK) go all-in, the new `[call_allin]` list (TT+, AQs+, AKo, 3.8%
of hands) calls, the rest fold. A chart without that section falls back to four_bet.
Test: `test_range_expert_calls_a_shove_only_with_the_allin_range`.

**Run 10 result (size-aware narrowing, 200 hands).** 0 timeouts, 0 rejections, 0 fallbacks.
−547 chips (−14 ± 170 bb/100). The JJ-vs-AK flip cost 2,930; without it, +2,383. No more
one-pair call-offs: the only postflop call of 300+ was a made K-high flush on the turn (84%
equity). Decision quality was the best of any run: regret 2.5 bb per decision, river 2.2 bb
(runs 4–8: 13–29), turn 3.5 bb, preflop best move 52%. VPIP 28%, PFR 21%, 0 limps, first-in
opens 30%.

New setup, runs 7–10, 800 hands: +87 ± 111 bb/100. Old setup, runs 4–6, 500 hands:
+39 ± 123.

**Run 11 result (all-in calling range, 200 hands).** 0 timeouts, 0 rejections, 0 fallbacks.
−132 chips (−3 ± 46 bb/100). The quietest run so far: the biggest loss was 290 and the biggest
win 418. No preflop shoves came up, so the new all-in range wasn't exercised. Lowest regret yet:
1.7 bb per decision (preflop 1.2, flop 1.4). VPIP 32%, PFR 24%, 0 limps, first-in opens 40%.

**Summary after 1,500 live hands:**

| setup | hands | bb/100 (95%) | regret per decision |
|---|---|---|---|
| old (runs 4–6) | 500 | +39 ± 123 | 4.9–7.2 bb |
| new (runs 7–11) | 1,000 | +69 ± 89 | 1.7–4.8 bb, falling with each fix |

On chips, the new setup is ahead but the difference is not significant. Several thousand more
hands would be needed. On the grader's decision quality, the improvement holds across runs.

The learned weights: preflop, the chart and Pluribus in position (range 0.61–0.68); out of
position first in, the `aggressor` keeps 1.00. Postflop, the `aggressor` has ~1.00 on the flop
and on unopened turns, Pluribus leads facing bets in position, and `value` leads on unopened
rivers out of position. The flop being all-aggressor is the next thing to examine: the one-step
grader still credits a pot bet with the shove's value when stacks are deep.

**Run 12 (2026-12-14, 200 hands): −138 chips, −3 ± 229 bb/100; 0 timeouts, 0 rejections,
0 fallbacks.** VPIP 36%, PFR 27%, no limps, regret 2.3 bb per decision. Two busts (rebuys worked
both times, ~1 s back in a seat):
* KK all-in on T-3-8 with a stack-to-pot ratio near 1 against a set of eights: a cooler.
* KTo on T-3-2: a limper bet 254 into ~185, and we raised to 947 with top pair. The vote was
  52% raise vs 43% call, with the `aggressor` holding 0.74 of the flop weight. The call of the
  shove after that was right (21% equity vs a 16% price); the raise was the mistake.
Down 3,955 at hand 150, the run won it back.

**Fix: the deep-stack credit only for value hands after the flop.** Over runs 10–12 the credit
(a pot bet gets the shove's value when SPR > 3) set the best option in 120 of 580 preflop and
39 of 166 flop decisions. Most of those shoves only looked good in hindsight, because the shown
hands would fold. Since the `aggressor` usually picks raise_pot, it took the weight. The credit
now needs `street != preflop` and equity above 0.5 (`VALUE_EQ`). In a 1,500-hand sim from fresh
weights, the flop is no longer all-aggressor: Pluribus takes 0.99 in position facing a bet,
aggressor 0.70 out of position facing one, and aggressor 0.53 / value 0.47 out of position first in.
The live weights were trained under the old credit, so all 18 contexts were reset before run 13
(opponent profiles kept; run 12's weights are in `data/learners-run12-200hands-20261214.json`).
New test: `test_grader_preflop_open_is_not_credited_with_the_shove`.

**Run 13 (2026-12-14, 200 hands, paused at 120 and resumed): +3,526 chips, +88 ± 265 bb/100;
0 timeouts, 0 rejections, 0 fallbacks.** VPIP 26%, PFR 21%, no limps. This was the first run with
the fix and fresh weights, and the flop went passive: 17% best-move rate and 7.3 bb regret over
58 decisions, mostly from checking or calling trips, top pair top kicker and an overpair where the
grader wanted a bet. With fresh weights Pluribus (prior 3) leads the flop. By the end, `value`
had 1.00 in flop|IP|unopened and `aggressor` 0.58 in flop|OOP|unopened, after only 4–31 decisions
per flop context. Totals for runs 4–13 (1,900 hands): +21,118 chips, +56 ± 68 bb/100.
`WRITEUP.md` is the overview.

**Hand histories.** Every hand is written twice: `logs/hands-YYYYMMDD.jsonl` (machine-readable)
and `logs/hands-YYYYMMDD.md` (readable). The readable copy has each street's actions, our
decision annotated (context, equity vs price, the vote, the top expert weights, latency), the result,
what the learner took from it (option values, which experts were closest), and a running total.
`python -m tools.hand_history [files] [--dealt-only]` renders older logs.
* `python main.py ... --trace logs/trace.jsonl` records every server message for debugging.

## 9. Things I could not verify (no API key here)

* Nothing has touched the live server. The fake server (`tests/fake_server.py`) follows the spec as closely as I could read it, but it is my interpretation. **Start live with `--strategy check_fold --max-hands 50`** and check the log with `python -m tools.analyze_logs`.
* `amount_mode` semantics, players who are sitting out or posting dead blinds (they could shift position names), and the exact `table_state` shape during a resync.

## 10. Simulation results (5,000 hands each, seed 11, ~3.5 min per run)

Opponents: tag (your chart + pot odds), station, maniac, nit, random. Win rates in bb/100:

| Hero | Hero | tag | station | maniac | nit | random |
|---|---|---|---|---|---|---|
| ensemble, KT (default) | **+4070** | +5336 | −3194 | −3214 | −141 | −2856 |
| ensemble, Hedge | **+5774** | +3460 | −3043 | −3280 | −56 | −2856 |
| range only (baseline) | **+2513** | +6705 | −2813 | −3474 | −77 | −2854 |

**How to read this: don't rank anything yet.** The table is absurdly soft: station, maniac and
random each rebought about 1,500 times in 5,000 hands, so anything tight wins thousands of bb/100,
and variance swamps the differences between heroes (the same tag bot ranges from +3,460 to
+6,705 across runs). What the runs *do* show: the whole pipeline (decide → value model at hand
end → KT update → save) runs end to end at about 40 ms per hand, and the learners pick up
sensible patterns.

Learned weights from the KT run (saved in `data/sim_learners.json`; `--report` prints them):
* **aggressor** dominates most spots: betting into stations and random bots is profitable, and the value model's fold-equity prior rewarded it (that prior has since been fixed, §4).
* **range** keeps all the weight in preflop|IP|unopened (p = 1.0), but it gets **p = 0 in preflop|OOP|vs_raise** (regret −33 against the vote). That's the §3 behaviour in practice: pure KT drops your chart wherever it trails.
* Skeptic's wealth stays between 0.93 and 1.08 everywhere: losses differ only slightly between experts, so KT bets small. In this game no expert beats the vote by enough to grow its capital.

**Before trusting comparisons** (next steps): tougher, more realistic opponents (e.g. several tag/nit variants, or copies of the ensemble), 20k+ hands over several seeds, and reporting confidence intervals. I'd also **not** copy `sim_learners.json` into live play yet: it learned to exploit stations and maniacs, which real bots probably aren't.

## 12. Real hand histories: a Pluribus expert and a data-driven simulator (2026-12-11)

You asked to combine our data with real hand histories, on the idea that if we hold up against
near-optimal play we should do fine against other bots.

**Data.** `external/phh-pluribus/`: the 10,000 hands Pluribus played against professionals
(Brown & Sandholm, *Science* 2019), in the open PHH format, from `uoftcprg/phh-dataset` (MIT).
They're 6-max at 100bb (blinds 50/100, stacks 10,000), the same depth as Open Poker's 2,000-chip
buy-in, and **every player's hole cards are logged**, folds included. `datasets/phh.py` replays
them into 91,356 decision points (15,169 by Pluribus) with the same quantities the live bot sees.
Sanity check: Pluribus opens UTG 18.5% (raise-or-fold), defends the BB 42%, bets about 1 time in
3 when checked to, and folds about half the time facing a bet.

The 36M-hand HandHQ archive (real online players, 2009) is in the full dataset on Zenodo, not on
GitHub. It shows ordinary human play rather than near-optimal play, so I haven't used it yet.

**The imitation policy** (`learning/imitation.py`, `python -m tools.build_policy`): action
frequencies keyed by features the bot computes live.
* Preflop: position × raises so far × exact hand class.
* Postflop: street × IP/OOP × bet size faced × heads-up/multiway × an equity decile.
* Hierarchical Dirichlet smoothing, from specific to coarse. At each key, Pluribus's own counts
  are backed by all six players' counts at the same key. A unit test caught a first version that
  let Pluribus's *generic* frequencies override hand-specific data; it's fixed.

It's used twice:
* `pluribus` **expert** in the ensemble (prior weight 3, like the chart);
* `ImitationBot` **opponents** in the simulator, which sample from the same table.

Limits: it's a frequency table, not Pluribus. There's no card removal or board texture beyond
the equity decile, bet sizes are folded into half-pot/pot/all-in, and the table doesn't adapt.

**Our data** (`python -m tools.fit_profiles` → `data/opponent_profiles.json`): per Open Poker
bot, how often it opens, limps, continues or re-raises against a raise, bets when checked to, and
folds or raises facing a bet. Each bot is shrunk toward the pool. From 118 hands and 33 opponents
so far, the pool continues against preflop raises 33% of the time, but **folds only 36% facing a
postflop bet and raises 17%**; Pluribus folds 48% and raises 10%. Older logs are repaired for
the street-label bug (§8b). `ProfileBot` reproduces each profile by thresholds on hand rank
(preflop: share of combos ranked above; postflop: share of live combos our made hand beats).

**Experiment.** 5,000 hands per run, 2 Pluribus bots + 3 fitted Open Poker bots, bb/100:

| Hero | seeds | mean | runs |
|---|---|---|---|
| ensemble **with** the Pluribus expert | 6 | **+354** | 404, 79, 193, 346, 556, 548 |
| ensemble without it | 6 | **+352** | 148, 398, 642, 426, 0, 497 |
| pure Pluribus imitation | 2 | +85 | 235, −66 |
| range chart only | 2 | −41 | −42, −40 |
| ensemble with the expert, vs **5 Pluribus bots** | 2 | +22 | −40, +85 |

What this says:
1. **Near-optimal play holds up but doesn't win much.** Against 5 Pluribus imitations the
   ensemble breaks even, and so does the imitation itself. It's hard to exploit, but it doesn't
   exploit others either: "do OK" (not lose) yes, "make money" no.
2. **Adding the Pluribus expert doesn't change results here** (paired difference 2 ± 151 bb/100).
   The profit comes from the exploitative experts (aggressor/value) betting into bots that fold
   too little.
3. **The learner hands Pluribus the defensive spots.** Its weight averages 0.41 / 0.30 facing a
   preflop raise (IP / OOP) and 0.38 / 0.49 facing a river bet, and is near 0 elsewhere. These are
   the call-or-fold spots where being balanced matters. Everywhere else, aggression wins against
   this table.
4. The range chart alone now loses (−41) against a table that includes sharp opponents: a fixed
   chart with pot-odds postflop play is too passive.

Caveats: the fitted bots come from ~100 hands, they're crude postflop, and part of the aggressor's
weight is still the one-step grader's preference for betting (§4). These sim numbers are for
comparison only.

**Recommendation:** run live with the Pluribus expert. It costs nothing in the simulator, it
anchors the defensive spots, and it's insurance against bots that are stronger than our fitted
profiles. Don't warm-start the live learners from the simulator: its weights are tuned to crude
profile bots. Refit the profiles once a few hundred more live hands exist
(`python -m tools.fit_profiles`).

## 11. Open questions for you

Settled on 2026-12-11: standard range chart ✅, deterministic vote ✅, per-context weights ✅.

Settled on 2026-12-11: the range's role is KT with prior mixing, λ = 0.3 ✅; the grader stays one-step estimated value with its betting bias fixed ✅.

1. A multi-street grader (counting value from later streets) would remove the remaining
   preference for shoving with top pair. It's a bigger piece of work; worth it once more live data exists.
2. Fold rates by bet size (small vs big bets) once each opponent has enough observations.
3. Pluribus expert (§12): run it live? (Recommended.) And should the HandHQ archive of human play be added
   for a second, "typical human" imitation?

Note: the simulation numbers in §10 were produced with the earlier placeholder chart and the old grader; §3 has the newer runs.
