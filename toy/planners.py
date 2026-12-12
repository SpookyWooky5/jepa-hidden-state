"""MPC planners for the cliff toy. All of them use the same CEM and the same cost.

Cost of an action sequence = sum over the horizon of the distance from each predicted state to the goal.
LeWM scores only the final state; with that cost, once the goal is within the horizon many plans tie
(including ones that wander first) and the agent dithers, so we sum over all steps instead.
The cost knows nothing about the pit: a planner can only avoid it through what its model predicts.

Planners (the 'kind' string):
    mse          learned MeanModel, one deterministic rollout per candidate      (LeWM-style)
    flow         learned FlowModel, K sampled rollouts per candidate, mean cost   (the fix)
    oracle       true simulator, K sampled rollouts per candidate, mean cost     (upper bound)
    oracle_mean  true simulator with the gust switched off: the exact mean dynamics. If this fails
                 like `mse`, the failure comes from predicting the mean, not from a badly trained model.
    random       uniformly random actions                                        (lower bound)
"""

from dataclasses import dataclass

import torch

from planning.cem import cem

from .cliff_env import CliffConfig, clip_action, in_pit, step

KINDS = ("mse", "flow", "oracle", "oracle_mean", "random")


@dataclass
class PlanConfig:
    horizon: int = 6
    n_samples: int = 256
    n_elites: int = 32
    n_iters: int = 5
    init_std: float = 1.0
    k_futures: int = 16  # sampled futures per candidate for `flow` and `oracle`
    flow_steps: int = 10  # Euler steps per flow-matching sample


def imagine(kind, s0, actions, k, cfg: CliffConfig, pcfg: PlanConfig, models: dict, generator):
    """Roll out action sequences [n, h, 2] from state s0 [1, 2] in the planner's model.

    Returns imagined states [n, k, h+1, 2]: k futures per sequence (k = 1 for deterministic kinds).
    """
    n, h, _ = actions.shape
    acts = clip_action(actions, cfg.max_step).repeat_interleave(k, dim=0)  # [n*k, h, 2]
    s = s0.expand(n * k, 2).clone()
    states = [s]
    for t in range(h):
        a = acts[:, t]
        if kind == "mse":
            s = s + models["mse"](s, a)
        elif kind == "flow":
            s = s + models["flow"].sample(s, a, pcfg.flow_steps, generator)
        elif kind == "oracle":
            s = step(s, a, cfg, generator, stochastic=True)
        elif kind == "oracle_mean":
            s = step(s, a, cfg, stochastic=False)
        else:
            raise ValueError(kind)
        states.append(s)
    return torch.stack(states, dim=1).view(n, k, h + 1, 2)


def n_futures(kind: str, pcfg: PlanConfig) -> int:
    return pcfg.k_futures if kind in ("flow", "oracle") else 1


def make_cost_fn(kind, s0, cfg: CliffConfig, pcfg: PlanConfig, models: dict, generator):
    goal = torch.tensor(cfg.goal, device=s0.device)
    k = n_futures(kind, pcfg)

    def cost_fn(actions: torch.Tensor) -> torch.Tensor:
        states = imagine(kind, s0, actions, k, cfg, pcfg, models, generator)
        dist = (states[:, :, 1:] - goal).norm(dim=-1).sum(-1)  # [n, k]: summed over the horizon
        return dist.mean(1)  # risk-neutral: average cost over the sampled futures

    return cost_fn


def _r(x: torch.Tensor):
    """Round to 2 decimals for compact JSON logs."""
    return (x * 100).round().div(100).cpu().tolist()


@torch.no_grad()
def run_episode(kind: str, cfg: CliffConfig, pcfg: PlanConfig, models: dict, seed: int, device: str,
                log_k: int = 8):
    """One MPC episode: plan, execute the first action in the true world, observe, replan.

    The environment's gusts come from their own generator seeded by `seed`, and each step draws exactly
    one coin, so every planner faces the same gust sequence for episode `seed`.

    For the visualizer, every step also logs (from a separate generator, so planning is unaffected):
      imagined: up to `log_k` futures of the chosen plan, as the planner's own model imagines them
      real:     `log_k` futures of the same plan in the true world
    """
    g_env = torch.Generator(device).manual_seed(seed)
    g_plan = torch.Generator(device).manual_seed(seed + 1_000_000)
    g_log = torch.Generator(device).manual_seed(seed + 2_000_000)
    goal = torch.tensor(cfg.goal, device=device)
    s = torch.tensor(cfg.start, device=device)
    traj, actions, imagined, real = [s], [], [], []
    plan = None
    outcome = "timeout"
    for _ in range(cfg.max_steps):
        if kind == "random":
            a = 2 * torch.rand(2, generator=g_plan, device=device) - 1
            plan = a.unsqueeze(0)
        else:
            # Warm start: shift last plan by one step and repeat its final action.
            init = None if plan is None else torch.cat([plan[1:], plan[-1:]], dim=0)
            cost_fn = make_cost_fn(kind, s.unsqueeze(0), cfg, pcfg, models, g_plan)
            plan = cem(
                cost_fn, pcfg.horizon, 2,
                n_samples=pcfg.n_samples, n_elites=pcfg.n_elites, n_iters=pcfg.n_iters,
                init_mean=init, init_std=pcfg.init_std, generator=g_plan, device=device,
            )
            a = plan[0]
            k = min(log_k, n_futures(kind, pcfg))
            imagined.append(_r(imagine(kind, s.unsqueeze(0), plan.unsqueeze(0), k, cfg, pcfg, models, g_log)[0]))
        real.append(_r(imagine("oracle", s.unsqueeze(0), plan.unsqueeze(0), log_k, cfg, pcfg, models, g_log)[0]))
        actions.append(clip_action(a, cfg.max_step))
        s = step(s.unsqueeze(0), a.unsqueeze(0), cfg, g_env)[0]
        traj.append(s)
        if in_pit(s, cfg):
            outcome = "fell"
            break
        if (s - goal).norm() <= cfg.goal_radius:
            outcome = "success"
            break
    return {
        "outcome": outcome,
        "steps": len(traj) - 1,
        "traj": _r(torch.stack(traj)),
        "actions": _r(torch.stack(actions)),
        "imagined": imagined,  # per step: [k, h+1, 2]; empty for `random`
        "real": real,  # per step: [log_k, h+1, 2]
    }
