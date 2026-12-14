# How the Open Poker bot works, and what changed it most

*Written 2026-12-14, after 13 live runs. The results cover runs 4–13 (1,900 hands); runs 1–3 were
shakedown runs. Details and the full history are in `DECISIONS.md`; this is the overview.*

## 1. What it is

A Python bot for Open Poker: 6-max no-limit hold'em between bots, 10/20 blinds, 2,000-chip
(100 bb) buy-ins, played over a WebSocket with JSON messages. It has a short time limit per
decision, so everything below runs in about 15–30 ms.

The design idea is **prediction with expert advice**. A set of simple poker "experts" each
recommends an action. A learner decides how much to trust each one, separately in each kind of
spot. After every hand, a grader scores what each expert recommended, and the learner updates.
A standard preflop chart is one of the experts, given extra prior weight, so the bot starts from
sound poker and moves away from it only where the data says to.

## 2. One decision, start to finish

```
server message ──> client/bot.py ──> strategy/ensemble.py ──> action ──> server
                                         │
                    features ─> experts ─> learner weights ─> vote ─> legal action
                                                                          │
hand ends ──> learning/ev_model.py grades each option ──> expert losses ──> KT update ──> save
```

1. **Game state** (`client/bot.py`, `client/state.py`). The client tracks seats, stacks, the
   board and every action, and asks the strategy for a move when it's our turn. If anything
   fails or runs too long, it falls back to a safe legal action. This has never been needed live.

2. **Features** (`strategy/features.py`). Each opponent gets a **range**: how wide their hand
   can be, from their preflop action (raised → top 15%, called → top 35%, otherwise any two
   cards), narrowed on later streets by what they did. A bet keeps 35–65% of the range
   depending on its size, a raise over a bet keeps 25–35%, and a call keeps 80%. Our **equity**
   is a Monte Carlo estimate against those ranges.

3. **Experts** (`strategy/experts.py`). Each one returns a probability distribution over five
   abstract actions: fold, passive (check or call), raise ½ pot, raise pot, all-in.

   | Expert | Plays like |
   |---|---|
   | `range` | the preflop chart in `ranges.toml` (open / call / 3-bet / 4-bet / call an all-in) |
   | `pluribus` | an imitation of Pluribus, built from its 10,000 published hands |
   | `pot_odds` | calls when equity beats the price, raises only clear favourites |
   | `value` | tight-aggressive, big bets with strong hands |
   | `aggressor` | loose-aggressive, bets when checked to, some bluffs |
   | `cautious` | pot control, needs a margin to call |
   | `push_fold` | all-in or fold when stacks are short relative to the pot |

4. **Contexts** (`learning/contexts.py`). There are 18 separate learners, one per
   street × in/out of position × situation: preflop unopened, facing a raise or facing a 3-bet;
   postflop first to act or facing a bet. A weight learned for river bluff-catching never
   affects preflop opening.

5. **The learner** (`learning/kt_experts.py`). This is KT coin-betting for learning with expert
   advice (Orabona & Pál 2016). For each expert, a bettor wagers on "the vote is doing worse
   than this expert", and its wealth grows when that's true. Weights are
   `p_i ∝ π_i · max(w_i, 0)`. There's no learning rate to tune, and the regret bound holds at
   every T. The prior π is 3 for `range` and `pluribus` and 1 for the others.
   **Prior mixing:** the weights actually used are `0.7·p + 0.3·π`, starting from the prior
   alone and phasing in over each context's first 50 decisions. So the chart always keeps a voice.

6. **The vote** (`strategy/ensemble.py`). A deterministic two-stage weighted vote: first
   fold vs passive vs raise, then the size within the winning group. Then a few rules:
   - **Raise or fold first in:** in an unopened pot, an equity expert's "call" becomes a small
     open (2.25 bb). In the small blind the hand also needs 40% equity, or it folds.
   - **Facing a preflop shove** (a raise costing 40% of our stack or more), the chart calls only
     with TT+, AQs+ and AKo, and goes all-in with its 4-bet range.

   The chosen action is converted to a legal amount and sent.

7. **Grading, after the hand** (`learning/ev_model.py`). For each decision, every option is
   valued relative to folding: checking is worth `equity × pot`, calling is
   `equity × (pot + call) − call`, and a bet combines fold equity with equity when called. Fold
   rates come from each opponent's learned history. Cards shown at showdown replace the guessed
   range, which is where real information comes from. Losses are normalised per decision to
   [0, 1]. Each expert is charged the loss of the action it most favoured, since that's the
   action it pushes the deterministic vote toward. The learner then updates, and the weights and
   opponent profiles are saved after every hand.

8. **Records.** Every hand is written to `logs/hands-YYYYMMDD.jsonl` (for analysis) and `.md`
   (readable, with each decision's equity, vote and expert weights, plus what the learner took
   from it). `python -m tools.compare_runs` summarises runs: chips with a 95% interval, VPIP/PFR,
   limping, and decision quality according to the grader.

## 3. Results so far

Runs 4–13: 0 timeouts, 0 rejected actions, 0 fallbacks.

| Run | Hands | Chips | bb/100 (95% interval) | VPIP / PFR | Open-limp | What changed before it |
|---|---|---|---|---|---|---|
| 4 | 265 | −1,740 | −33 ± 205 | 26 / 4 | 24% | (first stable setup) |
| 5 | 101 | +2,891 | +143 ± 211 | 22 / 9 | 11% | |
| 6 | 134 | +2,793 | +104 ± 147 | 17 / 7 | 7% | |
| 7 | 200 | +10,359 | +259 ± 277 | 26 / 16 | 0% | raise-or-fold, wider chart, modal loss |
| 8 | 200 | +6,097 | +152 ± 233 | 36 / 24 | 0% | |
| 9 | 200 | −1,991 | −50 ± 190 | 30 / 23 | 0% | grader: shown hands only call if they would |
| 10 | 200 | −547 | −14 ± 170 | 28 / 21 | 0% | rebuy fix |
| 11 | 200 | −132 | −3 ± 46 | 32 / 24 | 0% | size-aware ranges, all-in calling range |
| 12 | 200 | −138 | −3 ± 229 | 36 / 27 | 0% | |
| 13 | 200 | +3,526 | +88 ± 265 | 26 / 21 | 0% | grader: deep-stack credit fixed, weights reset |

| Setup | Hands | Chips | bb/100 (95% interval) | VPIP / PFR | Open-limp |
|---|---|---|---|---|---|
| Old (runs 4–6) | 500 | +3,944 | +39 ± 123 | 23 / 6 | 16% |
| New (runs 7–13) | 1,400 | +17,174 | +61 ± 81 | 30 / 22 | 0% |
| All (runs 4–13) | 1,900 | +21,118 | +56 ± 68 | 28 / 18 | 4% |

Over 1,900 hands the bot is up about 1,056 big blinds. The interval for all runs together
(−12 to +124 bb/100) still just includes zero.

**On chips, nothing is proven yet.** The standard deviation is about 15–17 bb per hand, so even
over 1,000 hands the 95% interval is about ±90–100 bb/100. Telling a good change from a neutral
one would take several thousand hands per setup.

**A caution about "regret per decision".** It fell from 5–7 bb in runs 4–6 to about 2 bb
recently, but part of that drop is the measuring stick changing. The grader was fixed twice
in that period, and each fix made it less optimistic about raising, which narrows the gap
between options by itself. Comparisons are only fair between runs graded by the same version.

## 4. The changes that mattered most

Ranked by how much they changed what the bot does, with the evidence for each.

### 1. Raise or fold, a wider chart, and scoring the action the vote follows (before run 7)
The biggest visible change. Runs 4–6 limped into 7–24% of unopened pots (including 7-2o from
the small blind) and raised only 4–9% of hands, while the pool plays about 42% / 19%. Three
changes, made together:
- **No open-limping.** A "call" in an unopened pot became a small raise.
- **A chart widened for this pool:** opens from 24% UTG to 54% on the button, with wider
  defence and 3-bets. The standard chart is kept as `ranges_standard.toml`.
- **Modal loss.** Experts used to be scored on their whole distribution. An expert advising
  "fold 70%, raise 30%" collected credit whenever raising was right, while the deterministic vote
  always followed its 70% fold. Scoring the action it actually pushes the vote toward fixed that
  mismatch, which had handed one expert 100% of the preflop weight.

Effect: limping went from 24% to 0% and has stayed there. PFR went from 4–9% to 16–27%.
Runs 7–8 were the two best runs (+259 and +152 bb/100), though both intervals are wide.

### 2. Prior mixing, λ = 0.3 (early, runs 1–3)
Without it, KT gave all the weight to a single expert after 2–3 hands, because early on
whether an expert gets weight depends only on the sign of its tiny regret. With the chart at
weight 0, the bot called a raise with 5-2o and folded QQ. Mixing keeps the chart at least about
11% of the vote, at the cost of an extra λT term in the regret bound. In simulation, a middle λ
beat both pure KT (λ = 0) and the prior alone (λ = 1) on both seeds.

### 3. Grader fixes: making "correct" mean correct
The learner can only be as good as the grader that scores it. Four biases were found in live
hands, and each one rewarded whichever expert raises most:
- **Contaminated fold rates (run 1).** Every preflop fold counted as "folding to a bet", so
  bots looked like they folded 60–74% to anything, and bluffs looked free.
- **Shown hands always called (fixed before run 9).** If an opponent later showed 6-4o, a
  K7o all-in from UTG scored +808, as if 6-4o would have called it. Now a shown hand calls
  only if it would continue against that bet.
- **Ranges ignored bet size (fixed before run 11).** After a big raise the opponent's range
  stayed wide. K7s called off 2,562 chips with an estimated 34% equity; with size-aware
  narrowing it's 11%, and the hand folds.
- **Deep-stack credit (fixed before run 13).** One rule credited a pot-size raise with
  the all-in's value whenever stacks were deep. It decided the grader's best option in 39 of 166
  flop decisions and 120 of 580 preflop decisions. As a result the `aggressor` expert held
  about 100% of the flop weight, and in run 12 KTo raised to 947 with top pair. The rule now
  applies only after the flop, and only when we're ahead.

These change what the learner learns, so the effect shows up in the weights more than in chips.
After the last fix, the simulated flop weights are spread across Pluribus, value and aggressor,
instead of the aggressor alone.

### 4. Reliability (throughout)
Not strategy, but nothing else matters without it. Reconnects with backoff that resets only
after the server confirms the connection. Rebuys done by leaving the table and rejoining, since
the server only allows rebuys away from the table (before this fix, a bust left the bot sitting
idle). Hand logs that survive the daily rollover at midnight UTC. Result: about 1,900 live hands
with no timeouts or rejected actions, and both busts in run 12 back in a seat within a second.

### Smaller ones
- **An all-in calling range** (before run 11): the chart used to treat a preflop shove like a
  normal raise and would call off 100 bb with 22. Now it calls only with TT+, AQs+ and AKo.
- **The Pluribus expert:** in simulation it neither helped nor hurt on chips. The learner
  hands it the defensive call-or-fold spots, which is where balanced play matters.

## 5. Known weaknesses and next steps

1. **The grader looks one street ahead.** It can't see value from later streets, so it still
   sometimes prefers shoving strong one-pair hands over betting smaller. A multi-street grader
   is the main structural improvement left.
2. **The flop just after a reset.** With fresh weights Pluribus leads the flop, and it checks and
   calls a lot. In run 13 the bot made the grader's best flop play only 17% of the time, mostly
   by checking or calling strong hands it should have bet (trips, top pair top kicker, an
   overpair). Each flop context has only seen 4–31 decisions so far. The weights are already
   moving: `value` has 1.00 in position when first to act, and `aggressor` 0.58 out of position.
   If that hasn't fixed it after a few hundred more hands, the warm-up period is too long.
3. **Sample size.** No change can be ranked on chips yet. Several thousand hands per setup are
   needed, or a lower-variance measure.
4. **A single caller.** The grader models everyone still to act as one representative caller.
   That underrates how often an early-position open ends up multiway.
