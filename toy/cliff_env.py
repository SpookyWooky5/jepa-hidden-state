"""Cliff-bridge toy world: what does a mean-predicting world model miss?

A point agent on a 2-D plane walks from START to GOAL. Between x = 2 and x = 8 it crosses a gusty
strip: after every move inside the strip, wind pushes it up or down by `gust` (each with prob 0.5).
Inside the strip, everything south of y = pit_y is a pit. Falling in is absorbing: the agent stays put.

    y
    ^          gust zone (wind ±gust in y)
    |      +--------------------+
  0 | S . .|. . . . . . . . . . |. . G
    |      +====== pit =========+
    +-------------------------------------> x
           2                    8      10

Why this design:
- The gust is symmetric, so the *average* next position is exactly the no-wind move. A model trained
  with MSE learns this average, so its imagined rollouts walk straight along the pit edge and never fall.
- A real agent on that path (y = 0, gust 0.6, pit at y < -0.5) falls with prob 0.5 on every gusty step.
- A safer path exists: walk a little north of y = 0. It costs a bit of progress, so a planner only
  takes it if it sees the *spread* of possible futures, not just their mean.
- Falling *freezes* the agent where it lands instead of dropping it to a pit floor. Then the one-step
  mean is exactly the no-wind move, so the mean model gets no hint of the danger. A deep pit would drag
  the mean down and partly reveal the risk, which would be an easier case for the mean model.

All functions work on batches: states have shape [..., 2], actions [..., 2].
"""

from dataclasses import dataclass

import torch


@dataclass
class CliffConfig:
    start: tuple[float, float] = (0.0, 0.0)
    goal: tuple[float, float] = (10.0, 0.0)
    zone_x: tuple[float, float] = (2.0, 8.0)  # x-range of the gust zone; the pit spans the same range
    pit_y: float = -0.5  # inside the zone, y < pit_y is the pit
    gust: float = 0.6  # wind pushes y by +gust or -gust, each with prob 0.5, every step in the zone
    max_step: float = 1.0  # actions are clipped to ||a|| <= max_step
    bounds: tuple[float, float, float, float] = (-1.0, 11.0, -3.0, 3.0)  # xmin, xmax, ymin, ymax
    goal_radius: float = 0.5  # success = within this distance of the goal
    max_steps: int = 20  # episode length; the straight path needs 10 steps


def in_zone(s: torch.Tensor, cfg: CliffConfig) -> torch.Tensor:
    return (s[..., 0] >= cfg.zone_x[0]) & (s[..., 0] <= cfg.zone_x[1])


def in_pit(s: torch.Tensor, cfg: CliffConfig) -> torch.Tensor:
    return in_zone(s, cfg) & (s[..., 1] < cfg.pit_y)


def clip_action(a: torch.Tensor, max_step: float) -> torch.Tensor:
    """Scale actions down to length <= max_step, keeping their direction.

    Clipping the length (rather than each axis to [-1, 1]) means moving sideways costs forward
    progress, so the safe detour is not free.
    """
    norm = a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return a * (max_step / norm).clamp(max=1.0)


def step(
    s: torch.Tensor,
    a: torch.Tensor,
    cfg: CliffConfig,
    generator: torch.Generator | None = None,
    stochastic: bool = True,
) -> torch.Tensor:
    """True dynamics. With stochastic=False the gust is 0: this is the mean dynamics."""
    a = clip_action(a, cfg.max_step)
    moved = s + a
    if stochastic:
        coin = torch.randint(0, 2, s.shape[:-1], generator=generator, device=s.device)
        sign = coin.to(s.dtype) * 2 - 1
    else:
        sign = torch.zeros(s.shape[:-1], dtype=s.dtype, device=s.device)
    # The wind acts where the agent ends up after its move.
    gust = cfg.gust * sign * in_zone(moved, cfg).to(s.dtype)
    moved = torch.stack([moved[..., 0], moved[..., 1] + gust], dim=-1)
    lo = torch.tensor([cfg.bounds[0], cfg.bounds[2]], dtype=s.dtype, device=s.device)
    hi = torch.tensor([cfg.bounds[1], cfg.bounds[3]], dtype=s.dtype, device=s.device)
    moved = torch.maximum(torch.minimum(moved, hi), lo)
    # An agent already in the pit does not move.
    return torch.where(in_pit(s, cfg).unsqueeze(-1), s, moved)


def collect_transitions(cfg: CliffConfig, n: int, seed: int, device: str = "cpu"):
    """Random-exploration data: (s, a, s') with states uniform over the map and random actions.

    Sampling states uniformly (instead of rolling out trajectories) is a toy shortcut: it gives the
    models even coverage of the bridge, the pit and the open ground without needing an exploration policy.
    """
    g = torch.Generator(device).manual_seed(seed)
    lo = torch.tensor([cfg.bounds[0], cfg.bounds[2]], device=device)
    hi = torch.tensor([cfg.bounds[1], cfg.bounds[3]], device=device)
    s = lo + (hi - lo) * torch.rand(n, 2, generator=g, device=device)
    a = clip_action(2 * torch.rand(n, 2, generator=g, device=device) - 1, cfg.max_step)
    s_next = step(s, a, cfg, generator=g)
    return s, a, s_next
