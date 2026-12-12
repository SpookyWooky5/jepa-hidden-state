# What this project is about, from the basics

This note is written for someone who knows calculus, linear algebra, basic probability, and what it
means to train a neural network with gradient descent. Everything else is built up along the way.

---

## 1. The setting: an agent that has to act

Think of a robot, a drone or an underwater vehicle. At each time step `t` the agent sees an
**observation** `o_t`, for example a camera image. It then chooses an **action** `a_t`, say "move 1 m
to the right". The world changes, and the agent sees a new observation `o_{t+1}`.

The agent is also given a goal, usually as an image of what the world should look like once the task
is done (a goal image `o_g`). Its job is to pick actions that get it there.

One way to do this is reinforcement learning, where the agent tries things, collects rewards and slowly
learns a policy. This project goes the other classic way. A model of how the world works is learned, and planning then
happens inside that learned model.

## 2. World models

A **world model** is a learned function that tells you what happens next if the world is in a given
state and you take a given action.

```
next state  ≈  model(current state, action)
```

With one of these you can plan by imagining. You try many candidate action sequences inside the model,
see which one is predicted to end up closest to the goal, and execute that one. Nothing has to be tried
in the real world first.

People also use "world model" for video generators that produce realistic clips. That meaning is not
intended here. The model in this project is action-conditioned, and its only purpose is to be planned with.

### 2.1 Why not predict pixels?

The obvious design takes an image and an action and outputs the next image. That wastes a lot of
effort. Most pixels, like the texture of the floor or flickering light, have nothing to do with the
task, but a pixel loss makes the network model all of them anyway.

## 3. JEPA world models: predicting in embedding space

A **Joint-Embedding Predictive Architecture (JEPA)** world model is made of two networks. The encoder
`E_θ` maps an image to a vector called the **embedding**, `z_t = E_θ(o_t)`, which might be 192 numbers.
The predictor `P_φ` takes the current embedding and an action and maps them to the next embedding,
`ẑ_{t+1} = P_φ(z_t, a_t)`.

Nobody hand-designs what the "state" is. The embedding is the state, and the encoder learns what to put
in it. Training is self-supervised. Pairs of consecutive frames are taken from recorded experience, and the
objective is to minimise

```
L_pred = E || P_φ(E_θ(o_t), a_t) − E_θ(o_{t+1}) ||²
```

There are no rewards and no labels. The model only learns to predict the embedding of the next frame.

### 3.1 The collapse problem, and SIGReg

This loss has a trivial solution. If the encoder maps every image to the same vector, say `0`, and the
predictor always outputs `0`, the loss is exactly zero and the model is useless. This failure is called
**collapse**.

Older methods avoided it with tricks, such as using a slowly updated copy of the encoder as the target,
or stopping gradients through the target. The model this project builds on, LeWorldModel (LeWM, 2026), uses a
cleaner fix from LeJEPA called **SIGReg**. It adds a second loss term that pushes the embeddings in a
batch to spread out like a standard Gaussian. You pick many random unit directions `u` and project every
embedding onto each of them, which gives 1-D numbers `uᵀz`. Then you penalise how far the distribution
of those numbers is from `N(0, 1)`, using a statistical test for normality.

If everything collapsed to a single point, each projection would be one spike, very far from `N(0, 1)`,
so collapse gets a heavy penalty. The total loss is

```
L = L_pred + λ · SIGReg(Z)
```

LeWM trains this end to end from pixels, with about 15 million parameters, on one GPU. It is the
baseline under test.

## 4. Planning with the learned model

Given the current image `o_t` and the goal image `o_g`, the encoder gives `z_t` and `z_g`. The planner then looks for
actions `a_t, …, a_{t+H−1}`, over a **horizon** of `H` steps, whose imagined end state lands close to
the goal:

```
ẑ_{t+1} = P(z_t, a_t),  ẑ_{t+2} = P(ẑ_{t+1}, a_{t+1}),  …   cost = || ẑ_{t+H} − z_g ||
```

### 4.1 The Cross-Entropy Method (CEM)

Searching over every possible action sequence is out of the question, so CEM is used instead. It is a simple
random search. It keeps a Gaussian over action sequences, with a mean and a standard deviation for each
step and each action dimension. Each iteration samples a few hundred candidate sequences from this
Gaussian, rolls each one out in the model and computes its cost. The best few (the "elites") are kept,
and the Gaussian's mean and std are refit to them. After a few iterations, the mean is the plan.

CEM needs no gradients. The code is in `planning/cem.py`.

### 4.2 Model-predictive control (MPC)

The plan is never trusted completely. Only its first action is executed. The agent then observes what
really happened and plans again from there. Because this repeats at every step, errors get corrected as they
show up.

## 5. The gap this project looks at: worlds that move on their own

Almost every benchmark used for JEPA world models (moving a point through two rooms, pushing a T-shaped
block, moving a robot arm) has one thing in common. Only the agent changes the world. If the agent does
nothing, nothing happens, and the same action from the same state always gives the same result.

Real environments don't behave like this. An underwater glider is carried by ocean currents, a drone
gets pushed around by gusts of wind, and the surroundings of a car change with traffic. The world
changes by itself, which is called **exogenous** change (coming from outside the agent), and it changes
randomly. So the question for this project is what happens to a JEPA world model and its planner when
the world has random, exogenous drift.

## 6. Why squared-error training predicts the average

Most of the project rests on the math in this section.

Start with a simple fact. If `Y` is a random variable, the constant `c` that minimises `E[(Y − c)²]`
is `c = E[Y]`. To see why, expand `E[(Y − c)²] = E[(Y − E[Y])²] + (E[Y] − c)²`. The first term does
not depend on `c`, and the second is zero exactly when `c = E[Y]`.

The same thing holds conditionally. A predictor trained with squared error, if it is flexible enough
and trained for long enough, learns

```
P*(z_t, a_t) = E[ z_{t+1} | z_t, a_t ]
```

which is the average next state given the current state and action.

In a deterministic world the average is the next state, so nothing is lost. In a random world it can
go wrong. Suppose a gust pushes the agent either 0.6 m up or 0.6 m down, each with probability ½. The
average push is 0, so the model predicts no push at all, which is the one outcome that never actually
happens.

### 6.1 When does predicting the average hurt planning?

It's tempting to conclude that since the model is wrong, planning must suffer. That doesn't follow
automatically, and whether the project has a result at all depends on it.

Let the planning cost be the squared distance from the final state to the goal. For a random final
state `z_H`,

```
E || z_H − g ||²  =  || E[z_H] − g ||²  +  tr Cov(z_H)
                     ─────────────────     ───────────
                     what an average-       how spread out
                     predicting model sees  the outcomes are
```

This is the same proof as before, applied to each coordinate. A model that predicts only the average
sees the first term and is blind to the second.

If the spread `tr Cov(z_H)` is the same for every action sequence, though, ignoring it doesn't change
which plan is best, and you would pick the same actions either way. Control theory calls this
**certainty equivalence**. Noise that is uniform everywhere, like wind of the same strength in every
direction and at every place, makes every planner somewhat worse, even one with a perfect simulator.
It doesn't put the average-predicting model at any special disadvantage.

The average-predicting model makes wrong decisions only when the spread depends on what the agent
does. One way this happens is when the drift is strong in some places and weak in others, so the
route decides how much risk you take. Another is when there are irreversible failures (walls, cliffs,
collisions), where being pushed left and being pushed right lead to completely different futures.

So the experiments have to contain situations like these, and they need a comparison planner that
uses the true simulator. The number that matters is the gap between the learned model's planner and
that oracle, rather than the raw drop in success.

## 7. The toy experiment: the cliff bridge

Before spending days on LeWM and images, the idea was tested in a world small enough to understand
completely (`toy/`).

```
    y
    ^          gust zone: wind pushes y by +0.6 or −0.6 every step
    |      +--------------------+
  0 | S . .|. . . . . . . . . . |. . G
    |      +====== pit =========+          (pit: y < −0.5 inside the zone)
    +-------------------------------------> x
           2                    8      10
```

The state is the agent's 2-D position, so there is no encoder, and the position plays the role of the
embedding `z`. Each action moves the agent up to 1 unit in any direction. Inside the gust zone, after
every move the wind pushes the agent up or down by 0.6, each with probability ½. Falling into the pit
is permanent. The agent stays where it fell and the episode counts as a failure.

The planner's cost is only the distance to the goal, and the planner is never told that the pit
exists. It can avoid the pit only if its model predicts that falling in leaves you far from the goal.

Here is why this setup tests the right thing. The shortest path (y = 0) runs right along the pit edge.
An agent on that path falls whenever the wind blows down, so with probability ½ on each gusty step. A
safer path a little to the north costs a few extra steps. Since the average gust is zero, an
average-predicting model imagines the walk along y = 0 as perfectly safe, and so it should pick the
risky path.

One design choice is subtle. The fallen agent stays where it landed, just below the edge, instead of
dropping to a pit floor far below. That keeps the one-step average exactly equal to "no wind", so the
average-predicting model gets no hint of danger. A deep pit would drag the average down and partly warn
the model, which would make the test easier.

### 7.1 The two learned models

Both are small neural networks trained on random-exploration data `(s, a, s')`.

The **mean model** (LeWM-style) is trained with squared error on `s' − s`, so by Section 6 it learns
the average.

The **flow-matching model** is a generative model that can produce samples of `s'` as well as its
average. You start from Gaussian noise `x_0 ~ N(0, I)`, and the target is the real outcome
`x_1 = s' − s`. The two are joined by a straight line, `x_τ = (1 − τ) x_0 + τ x_1` for `τ ∈ [0, 1]`.
The velocity along this line is `x_1 − x_0`, and a network `v(x_τ, τ, s, a)` is trained to predict it:

```
L_FM = E || v(x_τ, τ, s, a) − (x_1 − x_0) ||²
```

To draw a sample, take fresh noise `x_0` and follow the learned velocity,
`x ← x + Δτ · v(x, τ, s, a)`, for 10–20 small steps from `τ = 0` to `τ = 1`.

This is still a squared-error loss, so you might expect it to collapse to the average too. It doesn't,
because it regresses the velocity at a given noisy point and never the outcome itself. Different noise
draws flow to different outcomes, so the samples land on "up 0.6" and "down 0.6" and not somewhere in
between. The test `test_mse_learns_mean_flow_keeps_both_modes` in `tests/test_toy.py` checks this
directly.

### 7.2 The planners compared

All of them use the same CEM and the same cost. They differ only in how they imagine the future.

| Planner | How it imagines a candidate plan | Role |
|---|---|---|
| `mse` | one rollout of the mean model | what LeWM does |
| `flow` | 16 sampled rollouts of the flow model, cost averaged | the proposed fix |
| `oracle` | 16 sampled rollouts of the **true** simulator | best achievable |
| `oracle_mean` | one rollout of the true simulator with the wind switched off, i.e. the exact average | separates "predicts the average" from "badly trained" |
| `random` | random actions | floor |

`oracle_mean` is the most important control. If it fails in the same way as `mse`, the failure comes
from planning on the average itself and has nothing to do with neural-network error.

One implementation detail is worth knowing. The cost sums the distance to the goal over every step of
the plan, whereas LeWM uses only the last step. With a final-step-only cost, many plans tie once the
goal is within reach, including ones that wander around first, and the agent dithers.

### 7.3 Results

With exact dynamics and no learning (20 episodes, wind 0.6), the average-dynamics planner fell in 13
of 20 episodes, while the sampling planner reached the goal in 19 of 20. With no wind, both reach the
goal 20 of 20. So the core claim holds when there is no model error.

In a small smoke run with learned models, the undertrained mean model did not fall. Its imperfections
near the pit made it steer north by accident: the network smooths over the "frozen" region and makes
paths near the edge look slow. A learned model's errors can hide or imitate the effect under
study, and that is why `oracle_mean` is included.

In the full runs with learned models (3 seeds, 50 episodes per point each), enough data and training
make the accident go away. The MSE planner then behaves like the exact-average planner, and the flow
planner behaves like the true-simulator planner.

| gust | MSE (LeWM-style) | exact average | flow, sampled | true sim, sampled | random |
|---|---|---|---|---|---|
| 0.0 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.00 |
| 0.2 | 1.00 ± 0.00 | 0.87 ± 0.05 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.00 |
| 0.4 | 0.45 ± 0.33 | 0.51 ± 0.05 | 0.96 ± 0.03 | 1.00 ± 0.00 | 0.00 |
| 0.6 | 0.21 ± 0.08 | 0.21 ± 0.07 | 0.94 ± 0.03 | 1.00 ± 0.00 | 0.00 |
| 0.8 | 0.20 ± 0.07 | 0.20 ± 0.07 | 0.73 ± 0.07 | 0.78 ± 0.06 | 0.00 |

The table shows success rates, mean ± std over 3 training seeds × 50 episodes. The large MSE spread at
0.4 comes from model error near the pit edge going either way, with 0.82 / 0.52 / 0.02 across seeds.

Details, figures and caveats are in `docs/details.md` §1 and `figures/`.

## 8. From the toy to the real experiment

After the toy, the same comparison was run with the real model, LeWM (official code:
`github.com/lucas-maes/le-wm`), on its TwoRoom benchmark. In TwoRoom a point agent moves between two
rooms through a door, and the model sees it as images. A vertical drift was added to the environment
(Section 5), and the released model and fine-tuned variants were compared with planners that use the true
simulator, either on the mean or on samples. The results are in `docs/details.md` §2.

Zero-mean drift barely hurts LeWM. TwoRoom has no pit, so the spread of outcomes doesn't depend on the
action, and planning on the mean is fine (Section 6.1). Drift with a nonzero mean hurt more, and that
led to Section 10.

## 9. Why this matters beyond the toy

Planning routes for vehicles through ocean currents and wind is the same kind of problem. The medium
moves on its own and at random, and some routes are much riskier than others. Forecasts of the medium
(ocean or weather forecasts) are often available as well. Later work could go in a few directions:

- feed the forecast to the world model as an extra input;
- use a model that samples futures, like the flow model, in place of a single average;
- make the planner explicitly risk-averse, for example by scoring the worst 10% of sampled futures
  instead of their average.

## 10. Hidden parameters: what the model must carry beyond the current frame

The TwoRoom experiments (Section 8; numbers in `docs/details.md` §2) turned up something
unexpected. Random pushes that average to zero barely hurt LeWM. A push that stays fixed for a whole
episode, with a direction that changes from one episode to the next, hurt it badly. That
direction is called a **hidden parameter**. It belongs to this episode's world, no single image shows it, and the
agent has to work it out from what it has seen so far. Friction, mass and wind direction are other
examples.

One frame can't reveal which way the push goes. Two frames a few steps apart, together with the action
taken in between, can. If the agent pressed right but also moved 10 px up, something must be pushing it up.
LeWM's predictor is trained on 3 frames, so in principle it can make this inference. The open question
is whether it actually does, and whether the planner gets any benefit from it.

### 10.1 History at planning time

A practical detail turns out to matter a lot here. LeWM's own evaluation code gives the planner only
the current frame, even though the model was trained on 3, because the planning library never passes
frame history to the policy. A model evaluated that way can't use history, whatever it learned. For this reason a
separate planning loop was written (`planning/latent_policy.py`). It uses the same CEM, but it can give the
predictor the last 3 frames along with the actions that were actually executed between them.

This loop also replans after every 5-step block instead of after 25 steps, so new evidence gets used
quickly. That forced one more change. A planner that only scores where it will be 25 steps from now,
and replans every 5 steps, can keep postponing forever, since there is always another "25 steps from
now" ahead. The fix is to score the distance to the goal at the end of every block and sum
those scores. That cost is used whenever replanning happens every block.

### 10.2 The filter oracle: knowing the physics, not the parameter

To gauge how good a planner could be, comparisons are made against oracles that plan with the true simulator. The
plain **oracle** knows the physics and also this episode's push direction. The **filter oracle** knows
the physics but not the direction, so it has to infer the direction, just as the learned model would.

The filter oracle keeps a probability that the push is up and updates it with Bayes' rule after every
step. It compares where the agent actually went with where its action alone would have taken it. That
difference is the push for that step plus random noise. A positive difference makes "up" more likely,
by an amount that depends on how large the difference is relative to the noise:

    log-odds(up)  ←  log-odds(up) + 2 · s · d / σ²

Here `s` is the push strength, `d` the measured push for this step, and `σ` the noise level. During
planning, each imagined future first draws a direction from the current probabilities, so the plan has
to work reasonably well for both directions until the filter is sure. The `filter_mean` variant is also run, and it
plans on the probability-weighted average push instead of sampling.

For this a drift mode, `episode_noisy`, was added, in which each step's push is the hidden direction
plus Gaussian noise. Without the noise, a single step would reveal the direction exactly, and not
knowing it would cost nothing for trivial reasons.

### 10.3 The three-way gap

Comparing three planners splits LeWM's shortfall into two parts:

    oracle  →  filter oracle  →  LeWM
         (1)                (2)

Gap (1), from oracle to filter oracle, is the cost of not knowing the parameter for a planner that
infers it optimally. If it is small, the environment makes inference easy.

Gap (2), from filter oracle to LeWM, is everything the learned system adds on top: failing to infer the
parameter from images, plus ordinary model error. Comparing LeWM variants then separates these two.
One variant is trained with drift, one is trained without it, and one is given the true direction as an
input. That last one is an upper bound, because once the direction is handed to it, any remaining gap
has to be model error and can't be inference.

### 10.4 Linear probes: is the information there at all?

Suppose LeWM plans badly under a hidden push. There are two quite different explanations. Either the
information is not in its representation, because the embeddings never captured the movement that
reveals the push, or the information is there and the predictor doesn't use it.

A **linear probe** can tell these apart. The model is frozen, and its internal vectors are collected for many
situations where the answer is known (push up or down). The simplest possible classifier, a
logistic regression, is then fit to predict the answer from those vectors and tested on held-out episodes. If even
a linear classifier gets it right, the information is clearly present. If it scores at chance (50%),
the information is missing, or at least not there in a simple form.

Two traps came up along the way. The first was confounding. A persistent push moves the agent
steadily up or down, so in the middle of an episode the agent's position alone already hints at the
direction, and a probe could score well without the model knowing anything about the push. To avoid
this, the probe is run on windows that start at the first frame of an episode, where one frame really says
nothing and the probe scores about 50%, as it should. A position-only baseline is always reported as well.

The second trap was choosing what to probe. The predictor outputs a predicted next embedding, and the
push only shows up in it relative to where the agent is now. So the probe takes the predicted next embedding
together with the current one. A direct check is also made of whether the model's prediction error drops when
it gets more history, which it should if it uses history to infer the push.

### 10.5 Freezing the encoder

In these experiments only the predictor (and the small network that embeds actions) is fine-tuned, and
the image encoder is left alone. A single image can't show the push, so inferring it from history is
necessarily the predictor's job. Freezing the encoder isolates that part, and it makes each training
run take minutes instead of 40, which makes several seeds affordable.

## Glossary

| Term | Meaning here |
|---|---|
| observation `o_t` | what the agent sees at time `t` (an image) |
| embedding `z_t` | the vector the encoder produces from `o_t`; used as the state |
| predictor | network mapping `(z_t, a_t)` to the predicted `z_{t+1}` |
| JEPA | an architecture that predicts embeddings instead of pixels |
| collapse | the encoder mapping every input to the same embedding |
| SIGReg | LeJEPA's loss term that keeps embeddings spread out like a Gaussian |
| horizon `H` | how many steps ahead the planner imagines |
| CEM | sample candidates, keep the best, refit, repeat |
| MPC | execute one action, observe, replan |
| exogenous | caused by the world, not by the agent |
| oracle | a planner that uses the true simulator instead of a learned model |
| certainty equivalence | when the outcome spread is the same for all plans, ignoring it doesn't change the best plan |
| hidden parameter | a property of this episode's world (push direction, friction) that no single frame shows |
| filter oracle | true-physics planner that does *not* know the hidden parameter and infers it with Bayes' rule |
| linear probe | a logistic regression trained on frozen model features, to test whether information is present |
| three-way gap | oracle → filter oracle (cost of not knowing) → LeWM (inference + model error) |
| flow matching | a way to train a network that turns Gaussian noise into samples of a target distribution |
