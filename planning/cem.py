"""Cross-Entropy Method over action sequences (the planner LeWM and DINO-WM use).

Kept independent of any model or environment: it only needs `cost_fn(actions[N, H, A]) -> costs[N]`.
"""

import torch


@torch.no_grad()
def cem(
    cost_fn,
    horizon: int,
    act_dim: int,
    *,
    n_samples: int = 256,
    n_elites: int = 32,
    n_iters: int = 5,
    init_mean: torch.Tensor | None = None,
    init_std: float = 1.0,
    min_std: float = 0.05,
    generator: torch.Generator | None = None,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Return the final mean action sequence, shape [horizon, act_dim].

    Each iteration: sample candidates from a Gaussian, score them, refit the Gaussian to the
    lowest-cost `n_elites`. `min_std` stops the search from collapsing too early.
    """
    mean = torch.zeros(horizon, act_dim, device=device) if init_mean is None else init_mean.clone()
    std = torch.full((horizon, act_dim), init_std, device=device)
    for _ in range(n_iters):
        noise = torch.randn(n_samples, horizon, act_dim, generator=generator, device=device)
        cand = mean + std * noise
        cand[0] = mean  # always re-score the current mean, so a good plan is never lost to sampling
        costs = cost_fn(cand)
        elites = cand[costs.topk(n_elites, largest=False).indices]
        mean = elites.mean(0)
        std = elites.std(0).clamp_min(min_std)
    return mean
