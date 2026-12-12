# When does a latent world model need more than the current frame?

This is a small pilot study with [LeWorldModel](https://github.com/lucas-maes/le-wm) (LeWM), a JEPA world
model that plans by searching over actions in its latent space (CEM with MPC, no reinforcement learning).

![summary](figures/summary.png)

## Motivation

JEPA world models such as V-JEPA 2, LeJEPA and LeWM learn dynamics in an embedding space. An encoder turns
each frame into an embedding, a predictor guesses the next embedding from the current one and an action,
and a planner looks for actions whose predicted embeddings end up close to the goal's. Because the
predictor is trained with squared error, what it learns is the average next state given what it can see.

What it can see is often not enough. Sometimes the world moves on its own at random, a gust or a current,
and the average future may be one that never actually happens. Other times part of the world is hidden
from any single frame: the strength of a current, a friction coefficient, a mass, an object that has
gone out of view. These can only be worked out from history. Neither of these is automatically a problem
for planning, though. The question studied here is when it is: when does a JEPA world model have to carry
information beyond the current frame, and when can the planner get by without it?

## Approach

Every learned planner is compared against planners that use the true simulator, so that what the model
gets wrong can be told apart from what is just hard about the task. Planning is always CEM with MPC and
the same settings, and every number below is a success rate over 50 episodes with fixed seeds. Unless
stated otherwise, the TwoRoom numbers quoted here all come from one set of runs: the batched planner in
`planning/latent_policy.py` on evaluation seed 42, so the same 50 start and goal pairs throughout. The
other runs (a second evaluation seed, and an earlier sweep with stable-worldmodel's own planner) are
listed separately in `docs/details.md`. The study has three parts.

The first is a toy. A 2-D agent has to walk past a pit while a random sideways gust pushes it around. An
MSE predictor (like LeWM's) and a flow-matching predictor that can sample possible futures were trained
and compared with the true simulator planning either on samples or on the mean, over 3 seeds.

The second part moves to the real model. The released LeWM checkpoint for TwoRoom was used, and a
vertical drift was added to the environment: zero-mean noise, a constant push, or a push whose sign is
drawn once per episode and hidden from the agent. LeWM was also fine-tuned on replayed data with and
without drift (2 seeds).

The third part looks at the hidden sign more closely. Here the sign is fixed for an episode but every
step also gets some noise, so the sign can't be read off a single step and evidence has to be
accumulated. Three versions of the predictor were trained, 3 seeds each: one on data without drift, one
on drift data, and one on drift data with the true sign given as an extra input, as an upper bound.
Planning was done with 1 or 3 frames of history, and linear probes were used to check whether the sign
is represented anywhere. Two extra reference planners help read the results. The filter uses the true simulator but not the true
sign; it keeps a Bayesian posterior over the sign from the motion it has seen, which is about the best
any history-based model could do. The other, oracle_mean, uses the true simulator but ignores the drift,
which shows whether knowing the sign matters at all. Between them they split the gap between the
oracle and LeWM into the cost of not knowing the parameter and the model's own error.

## Hypotheses

These were the working hypotheses going into each part, before that part was run.

For the toy, squared-error training gives the mean, and the expected squared cost splits into
`‖mean − goal‖² + spread`. If the spread doesn't depend on the action, planning on the mean picks the
same plan anyway (certainty equivalence). The mean was therefore expected to fail only when the risk
depends on the action, for example when walking along the edge of a pit that can't be climbed out of.

For TwoRoom, zero-mean drift has no such risk, so it was expected to hurt LeWM only a little. A drift
with a non-zero mean is something the model never saw in training, so it was expected to hurt more, and
fine-tuning on drift was expected to help.

For the hidden sign, a predictor trained on per-episode drift and given a few frames of history was
expected to pick up the sign and close part of the gap to the oracle, with the sign-input model showing
how much could be gained. The filter was expected to land just below the oracle, and the sign was
expected to become linearly readable from the drift-trained predictor after 2 or 3 frames.

## Findings

In the toy, planning on the mean fails, and it fails because of the pit. At gust 0.6:

| planner | success |
|---|---|
| MSE predictor (LeWM-style) | 0.21 ± 0.08 |
| true simulator, mean dynamics | 0.21 ± 0.07 |
| flow-matching predictor, sampled | 0.94 ± 0.03 |
| true simulator, sampled | 1.00 |

The MSE model does exactly as badly as the exact-mean planner, so the training objective is the problem,
not learning error. Both walk right along the edge because the gust averages to zero. Planning on sampled
futures keeps a margin from the edge and gets almost all of the success back.

In TwoRoom, under LeWM's own protocol of executing a whole 25-step plan before planning again, zero-mean
drift barely hurt the released model. At a push of 80% of the agent's speed it went from 0.90 to 0.78,
which fits certainty equivalence since there is no pit to fall into. Drift with a non-zero mean looked
much worse: 0.36 for a constant push and 0.44 for the per-episode sign, while the mean-dynamics oracle
stayed at 1.00. Fine-tuning on zero-mean drift beat a no-drift control under that drift (0.91 vs 0.77,
means over 2 fine-tune seeds), but it did not fix the mean-shift case (means of 0.37 to 0.52).

The hidden sign turned out not to matter for planning, because replanning takes care of it. Most of the
drop under mean-shift drift came from LeWM's protocol of executing a whole 25-step plan before planning
again. Replanning every 5 steps instead, on the same 50 episodes, the released model went from 0.36 to
0.76 on constant drift and from 0.44 to 0.80 on the hidden sign (left panel). On the second evaluation
seed the open-loop numbers are lower still (0.22 and 0.38); the replanning runs were done on seed 42
only. Once the planner replans that often, knowing the sign
is worth almost nothing. The filter loses only 0.02 to the oracle, and a planner that ignores the drift
entirely loses nothing.

LeWM still sits about 0.15 below the oracle, and none of the things aimed at the sign closed that gap
(right panel). Drift training gave 0.84, history 3 vs 1 gave 0.84 vs 0.80 (p = 0.69), and even handing it
the true sign gave 0.82. No paired difference on the same episodes was significant, and the released model
already loses 0.12 with no drift at all, so this gap is the model's own error.

The probes show that the predictor doesn't carry the sign forward either. From the encoder's last 3 frames
a linear probe reads the sign with 0.88 accuracy. From the predictor's output plus the current frame it
does no better than position alone (0.66 vs 0.65). The drift-trained predictor does use history to predict
the next embedding better (its error goes from 0.157 to 0.107), so it isn't ignoring history, but it
doesn't keep a readable estimate of the hidden parameter.

One result remains unexplained: training on noisy drift made transfer to deterministic drift worse. The
drift-trained models scored 0.74 and 0.68 against 0.83 and 0.81 for the no-drift control (3 seeds each).
The direction is consistent across seeds, but no single paired comparison is significant, and the cause
has not been tested.

## Conclusion

Information beyond the current frame, whether about the spread of outcomes or about a hidden parameter,
only mattered for planning when a wrong action couldn't be undone. In the toy one gust into the pit ends
the episode, and a model that only predicts the mean fails. In TwoRoom nothing is irreversible, so
replanning every few steps cancels both the random drift and the hidden one, and what's left of LeWM's
failures is ordinary prediction error. Its predictor also discards the history it would need to infer the
hidden parameter, which didn't cost anything here but would in a harder setting.

So the question of how a JEPA world model should carry hidden state can only really be tested where
mistakes are costly and hard to correct. Contact tasks where friction or mass decides whether a push
works are one example. Navigation where a current can carry the agent somewhere it can't come back from,
or where a hidden object blocks the way, is another. The comparison set up here (true simulator, filter,
ignoring the parameter, a sign-given upper bound, and probes against a position baseline) should carry
over to those settings without changes.

## Limitations

Each cell is 50 episodes, so the standard error is about 0.05, and changing only the evaluation seed moved
the released model by as much as 0.14. Differences under about 0.1 are treated as unresolved unless a
paired test says otherwise.

Part 2 has 2 fine-tune seeds and part 3 has 3. The part 3 models only fine-tune the predictor, with the
encoder frozen and plain MSE loss, which is not LeWM's full training recipe.

When replanning every 5 steps, the goal distance is summed over all block ends. With LeWM's final-step-only
cost, frequent replanning makes even the true-simulator planner keep postponing arrival, and it drops to
0.55 with no drift.

TwoRoom gives the sign away within about 2 steps, so the near-zero filter gap is a property of this
environment and not a general result. Only one environment and one model family were studied, and the
toy's sampling predictor was not tried on LeWM.

## Repository

```
README.md                  this write-up
docs/background.md         the ideas from the basics (JEPA, SIGReg, CEM/MPC, certainty equivalence,
                           filter oracle, three-way gap, probes)
docs/details.md            every result table with caveats, and the reasoning behind each experiment
figures/, results/         figures and raw results (results/lewm_drift.jsonl has one line per evaluation)
toy/                       cliff toy: world, MSE and flow models, planners, interactive viewer
envs/two_room_drift.py     TwoRoom with drift modes (subclass of the stable-worldmodel env)
planning/                  CEM, true-simulator planners and the sign filter, and a batched latent CEM
                           planner that passes history to LeWM's predictor
scripts/                   evaluation, data collection, fine-tuning, probes, tables, figures
reproduce/                 one script per part with the commands that produced the numbers
tests/                     21 tests (toy, drift env vs simulator, planner rollout vs LeWM)
```

## Reproducing

The toy only needs `requirements.txt`. Run `bash reproduce/1_toy.sh` (about 35 min per seed on a GTX
1650), or `python -m toy.run_toy --tiny` for a one-minute end-to-end run.

Parts 2 and 3 need LeWM's environment: Python 3.10, `stable-worldmodel==0.1.0`, `transformers<5`,
`datasets<4.3` and le-wm's own dependencies, a clone of le-wm next to this repo (or set `LEWM_REPO`),
and the released TwoRoom checkpoint and dataset in `$STABLEWM_HOME`. Then run
`bash reproduce/2_tworoom_drift.sh` and `bash reproduce/3_hidden_sign.sh`.

`python -m pytest -q tests` runs the tests, and `python scripts/phase2_tables.py` and
`python scripts/summary_figure.py` rebuild the tables and the figure from the raw results.

The LeWM code, checkpoint and evaluation protocol come from
[lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) (MIT licence); `scripts/lewm_eval.py` is adapted
from its eval script.
