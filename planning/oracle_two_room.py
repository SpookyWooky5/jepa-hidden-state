"""Oracle planners for TwoRoom(-Drift): CEM over the *true* dynamics instead of a learned model.

These give upper bounds for the LeWM planner. They plan on the same schedule as LeWM's eval config:
a plan is `horizon` blocks of `action_block` env steps (5 x 5 = 25 steps), all executed before
replanning. They read the agent and target positions straight from the environments, so they need no
images.

    oracle       K sampled drift sequences per candidate, cost = mean final distance to the target
    oracle_mean  one rollout with the drift replaced by its mean (0 for the random modes)
    filter       like oracle, but does NOT know the episode's drift sign: it keeps a Bayesian posterior
                 over the sign (updated every step from observed vs commanded displacement) and each
                 sampled future first draws a sign from the posterior. Default "inference oracle".
    filter_mean  plans one rollout on the posterior-mean drift, (P(+) - P(-)) * strength, no noise.

Only episode-level modes (random_sign_episode, episode_noisy) have a hidden sign; for other modes
the filter planners reduce to oracle / oracle_mean.

Unlike LeWM's embedding cost, the cost here is the Euclidean distance in pixels between the final
agent position and the target. Both are "distance to the goal at the end of the plan".

`simulate` re-implements TwoRoomEnv._apply_collisions (stable-worldmodel 0.1.0) for batches of
positions. tests/test_two_room_drift.py checks it against the real environment step by step.
"""

import numpy as np
import torch


def env_params(env) -> dict:
    """Everything the simulator needs from one unwrapped TwoRoomDriftEnv."""
    return {
        "speed": float(env.variation_space["agent"]["speed"].value.item()),
        "radius": float(env.variation_space["agent"]["radius"].value.item()),
        "half": float(env.wall_thickness // 2),
        "axis": int(env.wall_axis),
        "doors": [(float(env.door_positions[i]), float(env.door_sizes[i])) for i in range(env.num_doors)],
        "mode": getattr(env, "drift_mode", "none"),
        "strength": float(getattr(env, "drift_strength", 0.0)),
        "region": getattr(env, "drift_region", "all"),
        "band": float(getattr(env, "door_band", 30.0)),
        "episode_sign": float(getattr(env, "true_sign", 1.0)),
        "noise": float(getattr(env, "drift_noise", 0.0)),
        "img": float(env.IMG_SIZE),
        "border": float(env.BORDER_SIZE),
        "center": float(env.WALL_CENTER),
    }


def sample_drift(pos, p, generator, mean_only: bool, sign=None):
    """y-drift for a batch of positions [..., 2], matching TwoRoomDriftEnv.sample_drift.

    `sign` (broadcastable to pos.shape[:-1]) overrides the true episode sign; the filter planners
    pass sampled signs or the posterior mean here."""
    shape = pos.shape[:-1]
    s, mode = p["strength"], p["mode"]
    if mode == "none" or s == 0.0:
        return torch.zeros(shape, device=pos.device)
    ep_sign = p["episode_sign"] if sign is None else sign
    if mode == "constant":
        d = torch.full(shape, s, device=pos.device)
    elif mode == "random_sign_episode":
        d = s * torch.as_tensor(ep_sign, device=pos.device, dtype=torch.float32).expand(shape)
    elif mode == "episode_noisy":
        d = s * torch.as_tensor(ep_sign, device=pos.device, dtype=torch.float32).expand(shape)
        if not mean_only:
            d = d + p["noise"] * torch.randn(shape, generator=generator, device=pos.device)
    elif mean_only:
        d = torch.zeros(shape, device=pos.device)
    elif mode == "random_sign":
        d = s * (torch.randint(0, 2, shape, generator=generator, device=pos.device) * 2 - 1).float()
    else:  # gaussian
        d = s * torch.randn(shape, generator=generator, device=pos.device)
    if p["region"] == "door":
        d = d * ((pos[..., 0] - p["center"]).abs() <= p["band"]).float()
    return d


def in_door(coord, p, margin=1.75):
    ok = torch.zeros_like(coord, dtype=torch.bool)
    for c, s in p["doors"]:
        ok |= (coord >= c - s - margin) & (coord <= c + s + margin)
    return ok


def step(pos, action, p, generator=None, mean_only=False, sign=None):
    """One env step for a batch: pos [..., 2], action [..., 2] in [-1, 1]."""
    a = action.clamp(-1.0, 1.0)
    drift = sample_drift(pos, p, generator, mean_only, sign)
    nxt = pos + a * p["speed"]
    nxt = torch.stack([nxt[..., 0], nxt[..., 1] + drift], dim=-1)
    lo, hi = p["border"] + p["radius"], p["img"] - p["border"] - p["radius"]
    nxt = nxt.clamp(lo, hi)
    ax = p["axis"] == 1  # vertical wall: crossing coordinate is x (index 0), door coordinate is y
    i_cross, i_door = (0, 1) if ax else (1, 0)
    c = p["center"]
    eff_lo, eff_hi = c - p["half"] - p["radius"], c + p["half"] + p["radius"]
    started_low = pos[..., i_cross] < c
    door = in_door(nxt[..., i_door], p)
    cross = nxt[..., i_cross]
    cross = torch.where(started_low & (cross > eff_lo) & ~door, torch.full_like(cross, eff_lo - 0.5), cross)
    cross = torch.where(~started_low & (cross < eff_hi) & ~door, torch.full_like(cross, eff_hi + 0.5), cross)
    out = nxt.clone()
    out[..., i_cross] = cross
    return out


def rollout_final(pos0, actions, p, generator=None, mean_only=False, sign=None, every=None):
    """pos0 [B, 2], actions [B, T, 2] -> final positions [B, 2], or, with every=k, the positions after
    every k-th step stacked as [B, T // k, 2]."""
    pos, out = pos0, []
    for t in range(actions.shape[1]):
        pos = step(pos, actions[:, t], p, generator, mean_only, sign)
        if every and (t + 1) % every == 0:
            out.append(pos)
    return torch.stack(out, 1) if every else pos


class SignFilter:
    """Exact Bayesian posterior over the hidden episode sign h in {+1, -1}.

    Model: y-drift d_t = strength * h + noise * eps_t (eps_t ~ N(0,1)) for episode_noisy, or
    d_t = strength * h for random_sign_episode. Each step we recover d_t = dy_observed - a_y * speed,
    which is exact whenever the y move was not clipped by the image border (the central wall only
    clips x, since it is vertical). Clipped steps carry no clean information and are skipped.
    Noise-free mode: one clean step reveals h (log-likelihood is +-inf); we use a tiny noise floor.
    """

    def __init__(self, p):
        self.p, self.logodds = p, 0.0  # log P(h=+1)/P(h=-1); prior 1/2
        self.sigma = max(p["noise"], 1e-3)

    def update(self, pos_prev, action, pos_now):
        p = self.p
        if p["mode"] not in ("random_sign_episode", "episode_noisy") or p["strength"] == 0.0:
            return
        if p["region"] == "door" and abs(pos_prev[0] - p["center"]) > p["band"]:
            return
        lo, hi = p["border"] + p["radius"], p["img"] - p["border"] - p["radius"]
        if not (lo + 1e-3 < pos_now[1] < hi - 1e-3):
            return
        a_y = float(np.clip(action[1], -1.0, 1.0))
        d = float(pos_now[1] - pos_prev[1] - a_y * p["speed"])
        s = p["strength"]
        # log N(d; s, sig) - log N(d; -s, sig) = 2 s d / sig^2
        self.logodds = float(np.clip(self.logodds + 2.0 * s * d / self.sigma ** 2, -50, 50))

    @property
    def p_plus(self):
        return 1.0 / (1.0 + np.exp(-self.logodds))


class OraclePolicy:
    """CEM over true dynamics. Mirrors the interface stable_worldmodel.World expects from a policy."""

    def __init__(self, kind="oracle", horizon=5, action_block=5, num_samples=300, n_steps=30, topk=30,
                 k_futures=16, seed=0, device="cuda", receding=None, cost="final"):
        assert kind in ("oracle", "oracle_mean", "filter", "filter_mean")
        self.kind, self.horizon, self.block = kind, horizon, action_block
        # env steps executed before replanning; default = whole plan (LeWM's TwoRoom eval schedule)
        self.receding = receding or horizon * action_block
        # "final": distance to the target after the whole plan (LeWM). "all": summed over the ends of
        # all blocks. With frequent replanning a final-only cost lets the planner postpone arriving
        # forever (it always plans to arrive 25 steps from now), so "all" is used there.
        assert cost in ("final", "all")
        self.cost = cost
        self.num_samples, self.n_steps, self.topk, self.k = num_samples, n_steps, topk, k_futures
        self.device = device
        self.gen = torch.Generator(device).manual_seed(seed)
        self.type = kind
        self.env = None

    def set_env(self, env):
        self.env = env
        self.buffers = [[] for _ in range(env.num_envs)]
        self.filters = [None] * env.num_envs  # created lazily at the first step of each episode
        self.prev = [None] * env.num_envs     # (position, action) of the previous step, for the filter
        self.sign_trace = [[] for _ in range(env.num_envs)]  # P(+) at each replanning point

    def set_seed(self, seed):
        self.gen.manual_seed(int(seed))

    @torch.no_grad()
    def plan(self, env) -> np.ndarray:
        p = env_params(env)
        pos0 = torch.as_tensor(env.agent_position, dtype=torch.float32, device=self.device)
        target = torch.as_tensor(env.target_position, dtype=torch.float32, device=self.device)
        mean_only = self.kind in ("oracle_mean", "filter_mean")
        k = 1 if mean_only else self.k
        n, h, b = self.num_samples, self.horizon, self.block
        sign = None  # None = the true episode sign (oracle, oracle_mean)
        if self.kind.startswith("filter"):
            pp = self._filter_now.p_plus
            if self.kind == "filter_mean":
                sign = 2.0 * pp - 1.0
            else:  # one sign per sampled future, shared across candidates (common random numbers)
                draws = (torch.rand(k, generator=self.gen, device=self.device) < pp).float() * 2 - 1
                sign = draws.repeat(n)  # matches the (n*k) layout below: index = cand * k + future
        mean = torch.zeros(h, 2, device=self.device)
        std = torch.ones(h, 2, device=self.device)
        for _ in range(self.n_steps):
            cand = (mean + std * torch.randn(n, h, 2, generator=self.gen, device=self.device)).clamp(-1, 1)
            cand[0] = mean
            acts = cand.repeat_interleave(b, dim=1).repeat_interleave(k, dim=0)  # [n*k, h*b, 2]
            every = b if self.cost == "all" else None
            final = rollout_final(pos0.expand(n * k, 2), acts, p, self.gen, mean_only, sign, every)
            d = (final - target).norm(dim=-1)
            cost = (d.sum(-1) if every else d).view(n, k).mean(1)
            elite = cand[cost.topk(self.topk, largest=False).indices]
            mean, std = elite.mean(0), elite.std(0).clamp_min(0.05)
        return mean.repeat_interleave(b, dim=0).cpu().numpy()  # [h*b, 2] per-step actions

    def get_action(self, info_dict, **kwargs):
        n_envs = self.env.num_envs
        if info_dict.get("_needs_flush") is not None:
            for i, f in enumerate(info_dict["_needs_flush"]):
                if f:
                    self.buffers[i] = []
                    self.filters[i], self.prev[i] = None, None
        terminated = info_dict.get("terminated")
        dead = np.asarray(terminated, dtype=bool) if terminated is not None else np.zeros(n_envs, bool)
        actions = np.full((n_envs, 2), np.nan, dtype=np.float32)
        for i in range(n_envs):
            if dead[i]:
                continue
            env = self.env.envs[i].unwrapped
            pos = np.asarray(env.agent_position, dtype=np.float64).copy()
            if self.filters[i] is None:
                self.filters[i] = SignFilter(env_params(env))
            elif self.prev[i] is not None:
                self.filters[i].update(self.prev[i][0], self.prev[i][1], pos)
            if not self.buffers[i]:
                self._filter_now = self.filters[i]
                self.sign_trace[i].append(round(self.filters[i].p_plus, 4))
                self.buffers[i] = list(self.plan(env)[: self.receding])
            actions[i] = self.buffers[i].pop(0)
            self.prev[i] = (pos, actions[i].copy())
        return actions.reshape(*self.env.action_space.shape)
