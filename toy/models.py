"""Two learned one-step world models for the cliff toy.

Both predict the state change delta = s' - s from (s, a). In the toy the state *is* the position, so
these play the role of a JEPA predictor acting on embeddings (z_t, a_t) -> z_{t+1}.

- MeanModel: trained with squared error, like LeWM's predictor. Its optimum is E[delta | s, a].
- FlowModel: conditional flow matching. It learns the whole distribution of delta and can sample it.
"""

import math

import torch
from torch import nn

from .cliff_env import CliffConfig


def mlp(d_in: int, d_out: int, hidden: int, depth: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = d_in
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), nn.SiLU()]
        d = hidden
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class Conditioner(nn.Module):
    """Normalises (s, a) to roughly [-1, 1] using the known map bounds (no data statistics needed)."""

    def __init__(self, cfg: CliffConfig):
        super().__init__()
        xmin, xmax, ymin, ymax = cfg.bounds
        self.register_buffer("center", torch.tensor([(xmin + xmax) / 2, (ymin + ymax) / 2]))
        self.register_buffer("half_range", torch.tensor([(xmax - xmin) / 2, (ymax - ymin) / 2]))
        self.max_step = cfg.max_step

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return torch.cat([(s - self.center) / self.half_range, a / self.max_step], dim=-1)


class MeanModel(nn.Module):
    def __init__(self, cfg: CliffConfig, hidden: int = 256, depth: int = 3):
        super().__init__()
        self.cond = Conditioner(cfg)
        self.net = mlp(4, 2, hidden, depth)

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(self.cond(s, a))

    def loss(self, s, a, delta) -> torch.Tensor:
        return ((self(s, a) - delta) ** 2).sum(-1).mean()


class FlowModel(nn.Module):
    """Conditional flow matching (rectified-flow / linear path).

    Training: x0 ~ N(0, I), x1 = delta, tau ~ U[0, 1], x_tau = (1 - tau) x0 + tau x1,
              loss = || v(x_tau, tau, c) - (x1 - x0) ||^2.
    Sampling: start at x0 ~ N(0, I) and integrate dx/dtau = v from tau = 0 to 1 with Euler steps.
    """

    def __init__(self, cfg: CliffConfig, hidden: int = 256, depth: int = 3, n_freq: int = 8):
        super().__init__()
        self.cond = Conditioner(cfg)
        # Sinusoidal features of tau help the network tell the start and end of the path apart.
        self.register_buffer("freqs", math.pi * 2.0 ** torch.arange(n_freq).float() / 2 ** (n_freq - 1))
        self.net = mlp(2 + 2 * n_freq + 4, 2, hidden, depth)

    def velocity(self, x, tau, s, a) -> torch.Tensor:
        t = tau.unsqueeze(-1) * self.freqs
        return self.net(torch.cat([x, torch.sin(t), torch.cos(t), self.cond(s, a)], dim=-1))

    def loss(self, s, a, delta) -> torch.Tensor:
        x0 = torch.randn_like(delta)
        tau = torch.rand(delta.shape[0], device=delta.device)
        x_tau = (1 - tau).unsqueeze(-1) * x0 + tau.unsqueeze(-1) * delta
        return ((self.velocity(x_tau, tau, s, a) - (delta - x0)) ** 2).sum(-1).mean()

    @torch.no_grad()
    def sample(self, s, a, n_steps: int = 10, generator: torch.Generator | None = None) -> torch.Tensor:
        x = torch.randn(s.shape, generator=generator, device=s.device, dtype=s.dtype)
        dt = 1.0 / n_steps
        for i in range(n_steps):
            tau = torch.full(s.shape[:-1], i * dt, device=s.device, dtype=s.dtype)
            x = x + dt * self.velocity(x, tau, s, a)
        return x


def train(model: nn.Module, s, a, s_next, steps: int, batch: int, lr: float, seed: int, log_every: int = 0):
    """Plain Adam + cosine decay on (s, a, delta) tensors already on the model's device."""
    torch.manual_seed(seed)
    delta = s_next - s
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator(s.device).manual_seed(seed)
    losses = []
    for i in range(steps):
        idx = torch.randint(0, s.shape[0], (batch,), generator=g, device=s.device)
        loss = model.loss(s[idx], a[idx], delta[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
        if log_every and (i + 1) % log_every == 0:
            print(f"    step {i + 1:5d}  loss {sum(losses[-log_every:]) / log_every:.4f}")
    return losses
