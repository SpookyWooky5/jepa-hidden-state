# Details: results, caveats and design decisions

The README is the summary. This document holds the fuller notes, with all the tables, the reasons for each design
choice and the caveats. The raw data is in `results/lewm_drift.jsonl`, one JSON line per evaluation, with
`tag` set to `sweep1`, `finetune` or `phase2`. The part-3 tables with every seed and the paired tests are
in `results/phase2_tables.md`. Background on the concepts is in `docs/background.md`.

A note on reading the numbers. Every cell is 50 episodes, so the binomial s.e. is about 0.05. Changing
only the eval seed moved the released model by up to 0.14 (no drift: 0.90 vs 0.76), so
differences under about 0.1 are treated as unresolved unless a paired test on the same episodes says otherwise.
"±" is the std over fine-tune seeds (2 or 3), all evaluated on the same 50 episodes.

Two planning schedules are used on TwoRoom. R25 is LeWM's own protocol: execute the whole 25-step plan and
score only the final step. R5 replans after every block of 5 steps and sums the goal distance over all
block ends. R5 needs that summed cost, because with a final-only cost and replanning every block even the
true-simulator oracle procrastinates (0.55 with no drift; see §3, Design).

A few rules were kept throughout. There is no RL, no reward model, no pixel decoder and no planner trick;
planning is always CEM + MPC. Every learned planner is reported next to planners that use the true
simulator. Seeds are fixed and configs are saved next to their outputs. Upstream code is used only after
checking its licence (le-wm: MIT).

Contents
1. Part 1: cliff toy (design, results)
2. Part 2: LeWM on TwoRoom with drift (reproduction, environment, sweep, fine-tuning, seed robustness)
3. Part 3: hidden per-episode sign (design, three-way gap, probes, transfer, replanning)
4. Caveats and bugs found

## 1. Part 1: the cliff toy (`toy/`)

### Design

The work started with a toy because LeWM experiments take hours per configuration on this GPU, while a 2-D toy
with known dynamics runs in minutes and has an exact oracle. It also isolates the mechanism. If the
effect did not show up even there, the full project would not be worth running. And it is the easiest
way to explain the idea to someone else.

The toy still runs on the GPU. The flow-model planner rolls out 256 candidates × 16 sampled futures
× 10 integration steps for every CEM iteration, which is much faster batched. Everything else in the toy
would run fine on the CPU.

#### World (`toy/cliff_env.py`)

The agent walks from (0,0) to a goal at (10,0) along a bridge, with a pit just south of the straight-line
path. In a gust zone (x between 2 and 8), every step adds a random sideways gust of ±δ, equally likely
either way, so its mean is zero. The pit is absorbing: an agent that falls in stays frozen there. That
makes the risk depend on the action. Walking near the edge is risky and walking further north is safe,
yet under the mean dynamics both look equally good. `stochastic=False` gives the exact mean dynamics,
which the `oracle_mean` planner uses.

#### Models (`toy/models.py`)

The two models were chosen to differ only in what they learn. The MSE model (LeWM-style) predicts the state
change and is trained with squared error, so it learns the conditional mean. The flow-matching model
uses conditional flow matching on a linear path and is sampled with an Euler integrator; it learns the
whole distribution of next states and can draw samples from it. Flow matching was picked as the simplest
well-understood generative objective, with no adversarial training and no variational bounds.

#### Planners (`toy/planners.py`)

All five planners use the same CEM (`planning/cem.py`). Only the world model inside changes.

| planner | world model used for planning | why it is there |
|---|---|---|
| `mse` | learned mean model | the LeWM-style system under test |
| `flow` | learned flow model, 16 sampled futures per plan | does a model that knows the spread fix it? |
| `oracle` | true simulator, 16 sampled futures | best achievable with this planner |
| `oracle_mean` | true *mean* dynamics, no learning | separates "planning on the mean" from "model error" |
| `random` | none | floor |

`oracle_mean` turned out to be the control that mattered most. In a small smoke run an undertrained MSE
model did not fall into the pit, but for the wrong reason. Its errors blurred the frozen region, so paths
near the edge looked slow and it steered away by accident. Model error can hide the effect, or exaggerate
it, and the only clean comparison is against a planner with the exact mean dynamics and no learning
error.

#### Other choices

The cost is summed over the planning horizon instead of taken only at the final step. LeWM scores only
the final step, but in the toy that made the agent dither, since many plans tie at the final step.
Summing the distance over the horizon fixed this without changing what is being compared.

Sampling planners average the cost over the sampled futures, E[cost] and not cost(E[future]). That
difference is what the hypothesis is about.

The gust is applied at the post-move position, and the pit freezes the agent where it lands. Both are
stated in code comments so the dynamics are unambiguous.

The environment seed equals the episode seed, and the planner seed is separate. The visualizer logs with
its own random generator, so turning logging on cannot change the plans.

The gust strength was swept over 0, 0.2, 0.4, 0.6 and 0.8, with 50 MPC episodes per cell and 3 training
seeds. One seed was not enough to trust the learned-model numbers.

#### Visualizer and tests

`toy/visualize.py` writes a `viewer.html` for each run. It steps through every episode and shows the
futures the planner imagined with its own model next to the futures the real world would have produced
for the same plan. It was built because a success rate alone does not show why a planner fails. Seeing
"the model thinks 0% chance of falling, the true world says 60%" makes the mechanism concrete, and it
helps when presenting the work.

`tests/test_toy.py` checks determinism under a fixed seed, the gust statistics, that the pit is
absorbing, CEM on a quadratic, and that the MSE model learns the mean while the flow model keeps both
modes.

### Results

Seeds 0, 1, 2 were run (`runs/toy/20261211-201836-seed0`, `-204706-seed1`, `-213434-seed2`;
`python -m toy.run_toy --seed S`, ~35 min each on the GTX 1650) and aggregated with
`python -m toy.aggregate <runs>` into `results/toy_summary.json`, which also has the per-seed numbers. A
seed changes the training data, the model init and the episode seeds. Background is in
`docs/background.md`, Section 7.

#### Planning success rate (50 MPC episodes per cell)

Mean ± std over 3 seeds, 50 episodes per seed per cell.

| gust | `mse` (LeWM-style) | `oracle_mean` (exact average) | `flow` (sampled) | `oracle` (true sim, sampled) | `random` |
|---|---|---|---|---|---|
| 0.0 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.00 |
| 0.2 | 1.00 ± 0.00 | 0.87 ± 0.05 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.00 |
| 0.4 | 0.45 ± 0.33 | 0.51 ± 0.05 | 0.96 ± 0.03 | 1.00 ± 0.00 | 0.00 |
| 0.6 | 0.21 ± 0.08 | 0.21 ± 0.07 | 0.94 ± 0.03 | 1.00 ± 0.00 | 0.00 |
| 0.8 | 0.20 ± 0.07 | 0.20 ± 0.07 | 0.73 ± 0.07 | 0.78 ± 0.06 | 0.00 |

Every failure of `mse`, `oracle_mean` and `flow` is a fall into the pit; there are no timeouts.
Figures are `figures/toy_success_vs_gust.png`, `figures/toy_trajectories.png` (gust 0.6) and
`figures/toy_prediction.png` (gust 0.6).

Planning on the average fails once the drift is random enough. At gust 0.6 the exact-average planner and
the learned MSE model both succeed only 21% of the time (3-seed mean). Both walk the pit edge, since the
average gust is zero. Because `mse` matches `oracle_mean`, which has no learning error at all, the
failure comes from predicting the average and not from training error.

Planners that average the cost over sampled futures (`flow`, `oracle`) keep a margin north of the pit and
succeed 94–100% at gust 0.6, so seeing the spread of outcomes fixes the problem. The learned flow model
gets within 6 points of the true simulator. The gap opens sharply around gust 0.5, which is where a
single gust can push an agent on the centre line into the pit.

#### Caveats

- 50 episodes per cell, so a success rate near 0.5 has a standard error of about 0.07.
- Three seeds. The only large seed-to-seed spread is `mse` at gust 0.4 (0.82 / 0.52 / 0.02). On seed 0
  `mse` (0.82) does noticeably better than `oracle_mean` (0.58), and on seed 2 it does far worse (0.02).
  The learned model is still slightly smoothed near the pit edge, which happens to steer it away (seen
  strongly in the undertrained smoke run, where `mse` never fell). So depending on the seed, model error
  can mask the effect or exaggerate it, and `oracle_mean` should always be reported alongside the learned
  model.
- At gust 0.8 even the true-simulator planner falls ~22% of the time. Some gust sequences can't be
  survived with 1-unit moves.
- The planner cost sums the distance to the goal over the horizon, where LeWM scores only the final step
  (see `toy/planners.py`).
- The flow planner is slow (~7 min per 50 episodes on the GPU) because it rolls out 256 candidates ×
  16 samples × 10 Euler steps per CEM iteration.
- In `figures/toy_prediction.png` the flow model's samples for the 8-step straight walk land in the pit
  58% of the time, against 70% for the true world. The model is somewhat less sharp than the true
  distribution but it captures the risk.

## 2. Part 2: LeWM on TwoRoom with drift

### Reproducing the baseline

The baseline was reproduced first, since a later degradation only means something if the pipeline gives the
published number on the unmodified task. The released TwoRoom checkpoint and dataset (10k
episodes) were used, and LeWM's eval protocol was kept unchanged: 50 episodes, eval seed 42, goal 25 steps ahead,
50-step budget, CEM with 300 samples × 30 iterations and top 30, and a 5-step horizon with action blocks
of 5.

A separate eval script (`scripts/lewm_eval.py`) was written without Hydra, so that the drift environment and
other planners can be plugged in. It was checked to give the same success rate on the same start/goal
pairs as the official `eval.py`. Getting the environment to run meant pinning stable-worldmodel 0.1.0,
transformers < 5 (because of the ViT checkpoint key names) and datasets < 4.3. The details are in the
commit history.

### Drift environment, oracles, sweep and fine-tuning: design

#### Environment (`envs/two_room_drift.py`)

This is a subclass of the original environment. Each step adds a vertical push to the agent before
collisions are resolved, so walls still behave normally. Strength is in pixels per step, directly
comparable with the agent's maximum speed of 5 px per step. Several drift modes were implemented because
they test different things.

| mode | what it is | why |
|---|---|---|
| `random_sign` | ±s, independently every step | zero-mean, memoryless noise: the certainty-equivalence case |
| `gaussian` | N(0, s²) every step | same but continuous, to check the result doesn't depend on the noise shape |
| `random_sign_episode` | one sign per episode, then constant | a hidden, persistent parameter that could in principle be inferred from history |
| `constant` | always +s | a plain shift in the mean dynamics |
| region `door` | drift only inside the band of the wall opening | puts the noise where the route is constrained, to see whether location matters |

#### Oracle planners (`planning/oracle_two_room.py`)

The oracles are batched torch re-implementations of the TwoRoom dynamics, including the border and wall
clamping, run inside the same CEM settings as LeWM. `oracle` samples 16 futures with the true drift and
`oracle_mean` uses the mean drift. They know the episode's drift sign, since they stand for the best one
could do with exact knowledge of the dynamics. A test checks that the oracle's simulator matches the real
environment exactly over 1000 random steps, so simulator bugs cannot leak into the oracle results.

#### Sweep with the released checkpoint (`reproduce/2_tworoom_drift.sh`)

The question here is what happens to a model trained on drift-free data when drift appears at test
time. For zero-mean drift the true mean dynamics are the drift-free dynamics, so the released model is
already roughly a mean predictor for that world. That makes this the purest test of planning on the mean
on the real system, with no retraining. `oracle`, `oracle_mean` and `random` were run on every setting so
that each LeWM number reads as a gap. LeWM vs `oracle_mean` is model error (or misspecification), and
`oracle_mean` vs `oracle` is the cost of ignoring randomness.

#### Fine-tuning on drifted data (`scripts/collect_drift_data.py`, `scripts/lewm_finetune.py`)

The next question was whether a model that has seen drift plans better under it. To build the data, the
first episodes of the original dataset were replayed, with the same start states and recorded actions,
with drift switched on. The only difference from the original data is then the drift. Replaying with
drift off was checked to reproduce the original dataset exactly (position error 0).

A control fine-tune was also run with the identical recipe on the same episodes without drift. Without it,
any gain could just be more training on this subset.

The recipe was shaped by the 4 GB GPU. It starts from the released weights and keeps the LeWM loss
unchanged (next-embedding MSE + 0.09 · SIGReg; 3 history frames; frameskip 5). Training used AdamW at lr
5e-5 with warm-up, kept small so the run stays close to the released model, fp16 autocast and batch 16 × 2
accumulation, for 600 steps, about 40 min each. Normalisation statistics come from the original dataset,
so the two fine-tunes see identically scaled inputs.

Both fine-tuned models were evaluated with and without drift, and later on the two mean-shift modes as well,
to see whether training on zero-mean drift helps with drift whose mean is not zero.

### Drift sweep, released checkpoint (tag `sweep1`)

This is the released LeWM TwoRoom checkpoint, trained without drift and evaluated unchanged under LeWM's
own protocol: 50 episodes, seed 42, goal 25 dataset steps ahead, 50-step budget, CEM 300×30 iterations,
top 30, horizon 5 × action_block 5. It runs through `scripts/lewm_eval.py`, which reproduces the
official 86% with no drift. Drift is a y-push added each env step before collisions; strength is in px
per step, and the agent moves at most 5 px per step. Raw data is in `results/lewm_drift.jsonl` and the
figure is `figures/lewm_drift.png`.

These sweep runs use stable-worldmodel's own CEM loop. Everything tagged `phase2`, including the numbers
quoted in the README, uses the batched planner in `planning/latent_policy.py`. The two give slightly
different numbers on the same episodes (released model, eval seed 42: 0.86 vs 0.90 with no drift,
0.38 vs 0.36 for constant drift, 0.44 vs 0.44 for the per-episode sign), so the two sets are not mixed
in any comparison.

| drift setting | oracle (true sim, sampled) | oracle_mean (true mean dynamics) | LeWM (released) | random |
|---|---|---|---|---|
| none | 1.00 | 1.00 | 0.86 | 0.20 |
| random_sign 1 | 1.00 | 1.00 | 0.86 | 0.22 |
| random_sign 2 | 1.00 | 1.00 | 0.82 | 0.26 |
| random_sign 4 | 1.00 | 0.92 | 0.78 | 0.32 |
| gaussian 2 | 1.00 | 1.00 | 0.84 | 0.32 |
| random_sign_episode 2 | 1.00 | 1.00 | 0.44 | 0.34 |
| constant 2 | 1.00 | 1.00 | 0.38 | 0.24 |
| random_sign 2 @door | 1.00 | 0.98 | 0.82 | 0.18 |
| random_sign 4 @door | 1.00 | 0.98 | 0.78 | 0.36 |

The modes:
- `random_sign`: ±s, i.i.d. every step.
- `gaussian`: N(0, s²) every step.
- `random_sign_episode`: one sign drawn per episode, then constant within it. The oracles know the sign.
- `constant`: always +s.
- `@door`: drift applies only inside the band of the wall opening.

Zero-mean, per-step drift hurts LeWM only mildly, from 0.86 to 0.78 at s=4, which is 80% of the agent's
speed. The true-mean-dynamics planner barely drops either (0.92 at s=4). This is the certainty-equivalence
case (`docs/background.md` §6.1). The noise does not depend on the action and there is no absorbing
hazard, so the average future already gives the right plan and a model that predicts the mean (LeWM,
trained with MSE) loses little. Most of the drop comes from executing 25-step open-loop chunks while being
pushed around, and not from choosing the wrong plan. Restricting the drift to the door band changes
nothing.

Drift that shifts the mean does break LeWM (0.38 for constant, 0.44 for per-episode sign), while the
mean-dynamics oracle stays at 1.00. This is read as model misspecification, since the training data never
contained a systematic push, rather than a failure to represent uncertainty. In principle the 3-frame
history could reveal the episode's drift, so fine-tuning on drifted data might recover much of this.
Part 3 tests that, and finds that most of the loss was due to executing 25 steps open loop (R25 vs R5,
below).

TwoRoom alone cannot show the effect the toy shows. In the cliff toy the MSE planner collapses (0.21 vs
0.94 for flow and 1.00 for oracle at gust 0.6) because the pit makes the spread of outcomes matter for
the decision. TwoRoom has no such hazard, and "true sim sampled" beats "true mean" only at s=4 (1.00 vs
0.92). No hazard was added to TwoRoom, since designing one in would decide the answer in
advance. Part 3 instead asks the hidden-parameter question on the unmodified task.

These are 50 episodes on one eval seed, so one episode is worth 2 points and differences of 4 points or
less are noise. The oracles plan with the exact simulator, including the wall clamp, which is verified
to match the env exactly in `tests/test_two_room_drift.py`.

### LeWM fine-tuned on drifted data (tag `finetune`)

Both runs start from the released checkpoint and use the identical recipe (`scripts/lewm_finetune.py`):
600 steps, effective batch 32, AdamW lr 5e-5, LeWM loss (next-embedding MSE + 0.09·SIGReg), about 37 min
each. The data are replays of the same first episodes of `tworoom.h5` (108,879 samples) with the recorded
actions, collected by `scripts/collect_drift_data.py`. The only difference is whether `random_sign` drift
of strength 4 is active, so `ft_none0` is the control for more fine-tuning on this subset.

| checkpoint | eval: no drift | eval: random_sign 4 |
|---|---|---|
| released | 0.86 | 0.78 |
| `ft_none0` (control) | 0.88 | 0.84 |
| `ft_random_sign4` | **0.98** | **0.92** |

These are the first fine-tunes, one seed each, evaluated with stable-worldmodel's planner. The 2-seed
re-run is under "Seed robustness" below.

Fine-tuning on drifted data helps under drift (0.84 → 0.92 against the control), as expected. It also
helps with no drift (0.88 → 0.98), which was not expected. The working guess is state coverage. Drift pushes the
agent into states the recorded trajectories never visit (e.g. along walls), so the predictor sees a wider
spread of states, which helps CEM. The coverage check in part 3 gives this only weak support (all
datasets visit the same 570 of 784 position bins). The other possibility is that the noise acts as a
regulariser on the latent dynamics. Either way this is a data-diversity effect and not evidence that the
model represents uncertainty.

Training loss is higher on drifted data (pred 0.054 vs 0.030 at step 500). The random part of the next
state is unpredictable, so an MSE model cannot fit it and predicts its mean.

Caveats: one fine-tune seed, one eval seed, 50 episodes (±2 points per episode).

#### Mean-shift drift (strength 2) with the fine-tuned checkpoints

| checkpoint | constant 2 | random_sign_episode 2 |
|---|---|---|
| oracle_mean (true mean dynamics) | 1.00 | 1.00 |
| released | 0.38 | 0.44 |
| `ft_none0` (control) | 0.36 | 0.36 |
| `ft_random_sign4` | 0.50 | 0.44 |

Fine-tuning on zero-mean drift does not fix mean-shift drift. It gains a little on constant drift (+14
points over the control) and nothing on per-episode drift, and the gap to the mean-dynamics oracle stays
above 50 points. That fits MSE training. In the training data the mean push is always zero, so the model
never needs to infer a persistent push from its 3-frame history. Whether it would learn to infer one when
trained on per-episode drift is what part 3 tests.

#### Seed robustness: fine-tunes re-run with 2 seeds (R25, history 1, tag `phase2`)

| | none | random_sign 4 | constant 2 | random_sign_episode 2 |
|---|---|---|---|---|
| oracle_mean (seed 43) | 1.00 | 0.94 | 1.00 | 1.00 |
| released (eval seeds 42 / 43) | 0.90 / 0.76 | 0.78 / 0.78 | 0.36 / 0.22 | 0.44 / 0.38 |
| `ft_none0` (fine-tune seeds 0 / 1) | 0.92 / 0.90 | 0.80 / 0.74 | 0.38 / 0.36 | 0.42 / 0.46 |
| `ft_random_sign4` (fine-tune seeds 0 / 1) | 0.98 / 0.94 | 0.90 / 0.92 | 0.48 / 0.44 | 0.46 / 0.58 |

Drift fine-tuning beats the no-drift control under zero-mean drift on both seeds (0.91 vs 0.77), so the
earlier finding holds. The no-drift gain is smaller and less certain (0.96 vs 0.91). On constant drift
`ft_random_sign4` is ahead on both seeds (+0.09), and on random_sign_episode the result is mixed.
Mean-shift drift is still not repaired under R25 (0.37–0.52 against 1.00 for the oracle), so that
earlier conclusion also stands.

Coverage does not clearly explain the no-drift gain. All three datasets visit the same 570 of 784
position bins. random_sign 4 has slightly higher entropy (8.30 vs 8.07 bits) but spends less time near
walls (0.115 vs 0.148). The wider-coverage story gets only weak support and the regulariser explanation
stays open.

#### Replanning ablation (random_sign 4, every-block cost, eval seeds 42 + 43)

| | replan every 5 | replan every 25 |
|---|---|---|
| oracle | 1.00 / 1.00 | 0.96 / 0.98 |
| oracle_mean | 0.98 / 1.00 | 0.92 / 0.94 |
| released LeWM | 0.88 / 0.74 | 0.76 / 0.76 |

Under zero-mean noise, replanning more often helps every planner a little. For LeWM the gain (0.81 vs
0.76) is inside the seed spread.

For mean-shift drift replanning matters much more. The released model, replanning every 5 steps with
history 3, scores 0.76 (constant) and 0.80 (random_sign_episode), against 0.36 and 0.44 under R25 on
the same eval seed (42). Seed 43 gives 0.22 and 0.38 under R25; R5 was run on seed 42 only. So
about two thirds of the mean-shift loss reported earlier was an artefact of executing 25 steps open
loop, and not of the model.

## 3. Part 3: a hidden per-episode sign (tag `phase2`)

### Design

The underlying question is what a JEPA world model must carry beyond the current frame. Before moving to
a new environment it was asked on TwoRoom, where everything is cheap and already understood. Part 3 has a
filter oracle and the three-way gap, per-episode drift with three predictors (a control, a drift-trained
model, and a model given the sign), and linear probes for the sign. The seed-robustness re-runs and the
replanning ablation in §2 were run in the same pass.

#### Compute budget

The full plan was estimated at 30+ hours on a GTX 1650 (4 GB), with about 15 available. These cuts brought it
down to that, and each one is listed as a caveat.

- Predictor-only fine-tuning on cached embeddings (`scripts/embed_cache.py`,
  `scripts/predictor_finetune.py`) for part 3. The encoder is frozen and run once over the dataset, so a
  fine-tune takes minutes instead of about an hour. This seems defensible because the hidden sign
  cannot be seen in any single frame. It is a dynamics question, and the predictor is the part that
  models dynamics; the encoder only has to keep position visible, and the released one already does. One
  side effect is that without encoder updates SIGReg has nothing to regularise, so the loss is plain
  next-embedding MSE.
- A batched latent CEM planner written for this project (`planning/latent_policy.py`) in place of stable-worldmodel's
  `World`/`CEMSolver` loop. This was also needed for correctness. stable-worldmodel never passes history
  to the model (`history_len` is ignored), so "does history help?" could not even be asked with it. The
  rollout is tested to match `LeWM.rollout` exactly (`tests/test_latent_policy.py`), and with no drift it
  gives 0.90 against the official 0.86.
- Oracle-type planners on the CPU, in parallel with LeWM on the GPU. The ground-truth simulator is tiny,
  and on the shared GPU it was slower than on 3 CPU threads.
- Two full fine-tune seeds instead of three for the seed-robustness check. The third was cut when GPU
  contention slowed everything down.

#### Replanning schedule and procrastination

History can only help if the model sees new frames, so part 3 needs the planner to replan often. With
LeWM's final-only cost and replanning every block (5 steps), even the true-simulator oracle dropped to
0.55 success with no drift. Each plan "arrives at step 25", the next replan pushes that arrival 5 steps
further out, and the agent never commits. Summing the goal distance over all block ends (`--cost all`)
rewards arriving early and fixes it; the oracle is back to 1.00. This is a cost on the same latent
distance, not a new objective or a planner trick. Part 3 uses this schedule (R5). The seed-robustness
check keeps LeWM's own schedule so it stays comparable with the earlier sweep, and the replanning
ablation changes only the replanning interval while keeping the every-block cost.

#### A drift mode that needs inference

The earlier `random_sign_episode` drift is `±s` every step with one sign per episode. One step then
reveals the sign exactly, and a filter trivially equals the oracle. `episode_noisy` adds Gaussian noise
to every step (`s·sign + N(0, σ²)`, here s = 2, σ = 2), so a single step is ambiguous and the sign has
to be accumulated over several.

#### Filter oracle and three-way gap

The filter planner uses the true simulator but not the true sign. It keeps a Bayesian posterior over the
sign, updated from observed displacements (the log-odds change by `2·s·d/σ²` per step, and steps where
the wall clipped the motion are skipped), and plans with samples from that posterior. This splits the
gap between the oracle and LeWM in two. Oracle → filter is the unavoidable cost of not knowing the
parameter, the best any history-based model could do. Filter → LeWM is the model's own shortfall.
`oracle_mean` and `filter_mean` (planning with drift 0, i.e. the mean) show how much knowing the sign
matters at all in this environment.

#### Three step-3 models

All three are predictor-only fine-tunes with 3 seeds each:
- `pft_none`: no-drift data (the control);
- `pft_epn`: `episode_noisy` data;
- `pft_epnsign`: `episode_noisy` data plus the true sign as an input. The sign is added to the action
  embedding through a learned vector initialised to 0, so the model starts identical to the others. This
  is the upper bound, what a model that inferred the sign perfectly could do.

All three are evaluated with 3 frames of history, and `pft_epn_s0` also with 1 frame. Transfer is tested on
`random_sign_episode` and `constant` drift.

#### Linear probes and their confounds

The first probe was confounded. One frame already predicted the sign 90% of the time, because once the
drift has acted for a while the agent's position says which way it was pushed. The redesign uses only
windows from the start of an episode ("from_start"), where position has not yet been pushed by drift.
It always reports a position-only baseline and the true-displacement ceiling, and it probes the
predictor's output together with the current-frame embedding, so the predictor is not credited with
information the encoder already had. Next-embedding MSE against history length is reported alongside.
See `docs/background.md` §10.4.

#### Coverage check

This tests the earlier guess that drift fine-tuning helped drift-free planning through wider state
coverage. It compares the visited-state histogram, its entropy, the near-wall fraction and the
nearest-neighbour distance between datasets (`scripts/coverage.py`).

---

### Results

#### Three-way gap on per-episode drift (`episode_noisy`, s = 2, σ = 2, R5)

| planner | success |
|---|---|
| oracle (true simulator, true sign) | 1.00 |
| filter (true simulator, Bayesian posterior over the sign) | 0.98 |
| oracle_mean / filter_mean (simulator with the mean drift, 0) | 1.00 / 1.00 |
| control `pft_none`, history 3 | 0.85 ± 0.03 (0.88, 0.86, 0.82) |
| `pft_epn`, history 3 | 0.84 ± 0.02 (0.84, 0.86, 0.82) |
| `pft_epnsign` (true sign as input), history 3 | 0.82 ± 0.05 (0.86, 0.84, 0.76) |
| `pft_epn_s0`, history 1 | 0.80 |
| released, history 1 / 3 | 0.80 / 0.78 |
| released, no drift, history 1 / 3 | 0.88 / 0.86 |
| random actions | 0.32 |

The `pft_*` models are predictor-only fine-tunes on frozen-encoder embeddings, 2000 steps, 3 seeds each
(`none` on no-drift data, `epn` on `episode_noisy` data, `epnsign` on the same data with the sign added
to the action embedding).

Oracle → filter is 0.02, so inferring the sign online costs almost nothing. Oracle → oracle_mean is
0.00. Under R5 even ignoring the drift costs nothing, because replanning every 5 steps corrects the push
before it matters.

Filter → LeWM is about 0.15, and none of the interventions moves it: not drift data, not 3 frames of
history, not even the true sign as an input. Paired sign tests on the same 50 episodes give p ≥ 0.58
for every model pair, and 0.69 for history 3 vs 1. Most of that gap exists without drift, since the
released model loses 0.12 to the oracle with no drift at all. So the gap is prediction and planning
error of the latent model, and not missing knowledge of the hidden parameter. Success also does not
depend on the sign (per-sign split in `results/phase2_tables.md`, A'').

#### Linear probes for the hidden sign

Windows start at the beginning of an episode ("from_start"), so position has not yet been pushed by the
drift. Logistic regression, 80/20 split by episode.

| feature | k = 1 | k = 2 | k = 3 frames |
|---|---|---|---|
| true displacement (ceiling) | 0.50 | 0.97 | 0.99 |
| encoder embeddings, concatenated | 0.53 | 0.80 | 0.88 |
| agent position only (confound baseline) | 0.51 | 0.57 | 0.65 |
| predictor output + current frame, control | ~0.53 | 0.57 | 0.62 |
| predictor output + current frame, `pft_epn` | ~0.56 | 0.59 | 0.66 |

The information is in the frames but not in the predictor's output. A linear probe reads the sign from
2–3 encoder frames, while from the predictor's output it does no better than position alone. Even so,
the drift-trained predictor does use history to predict better. Its next-embedding MSE on drift data
falls from 0.157 to 0.107 going from 1 to 3 frames of history, while the control's goes from 0.416 to
0.383. It models the drift implicitly, just not as a linearly readable "sign" variable. For planning
here this doesn't matter, because knowing the sign doesn't matter (oracle_mean = 1.00).

#### Transfer to noise-free drift (R5, history 3)

| | random_sign_episode 2 | constant 2 |
|---|---|---|
| all oracle and filter planners | 1.00 | 1.00 |
| released | 0.80 | 0.76 |
| control `pft_none` | 0.83 ± 0.03 (0.86, 0.80, 0.84) | 0.81 ± 0.01 (0.82, 0.82, 0.80) |
| `pft_epn` (3 seeds) | 0.74 ± 0.03 (0.72, 0.78, 0.72) | 0.68 ± 0.02 (0.66, 0.70, 0.68) |
| `pft_epnsign_s0` | 0.80 | 0.76 (corrected rerun) |

The drift-trained model transfers worse than the control, by 0.09 on random_sign_episode and 0.13 on
constant. With 3 seeds on each side the seed ranges don't overlap on constant (0.66–0.70 vs 0.80–0.82).
In the paired comparisons the control wins in 5 of 6 seed × drift pairs (the sixth is 5 vs 6), but no
single pair is significant on 50 episodes (p = 0.06–0.15, table A' in `results/phase2_tables.md`).

The cause has not been established. Two candidates, neither tested:
- (a) The `episode_noisy` data spends almost twice as long near walls (0.28 vs 0.15 of states), so the
  fine-tune shifts the predictor's capacity towards wall contacts.
- (b) The predictor learned to expect σ = 2 noise and hedges its predictions, which hurts when the drift
  is deterministic.

The sign-input model transfers like the released model (0.80 / 0.76). That is better than `pft_epn` but
no better than the control, and it is one seed only.

## 4. Caveats and bugs found

- Part 3 fine-tunes only the predictor, with the encoder frozen and no SIGReg (MSE only), whereas the
  part-2 fine-tunes train everything with LeWM's loss. Results from the two recipes are not directly
  comparable.
- The part-2 seed-robustness check has 2 fine-tune seeds, not the planned 3. Only the released model gets
  2 eval seeds; the fine-tunes are evaluated on eval seed 42.
- R5 is not LeWM's protocol. The every-block cost was added for this work. It is a cost on the same latent distance, not
  a new objective.
- There are two planner implementations. The part-2 sweep and the first fine-tune evaluation (tags
  `sweep1`, `finetune`) used stable-worldmodel's own CEM loop. Everything tagged `phase2` uses the batched
  planner written for this project, validated against `LeWM.rollout` (tests) and against the official success rate (0.90 vs
  0.86).
- One bug was fixed during the run. The first constant-drift result for the sign-input model used a random
  sign; it was fixed via `env.true_sign` and rerun. No other result was affected.
- The first probe was confounded, since position reveals the sign once the drift has acted and one frame
  gave 90%. It was redesigned with from-start windows and a position-only baseline (§3).
- TwoRoom makes sign inference easy, since about two steps of displacement reveal it. A filter gap near
  zero is a property of this environment and not a general claim.
