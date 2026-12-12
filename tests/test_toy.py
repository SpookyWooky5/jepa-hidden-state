"""Tests for the cliff toy: environment, CEM, and the claim that MSE learns the mean while flow
matching keeps both modes."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from planning.cem import cem  # noqa: E402
from toy.cliff_env import CliffConfig, clip_action, collect_transitions, in_pit, step  # noqa: E402
from toy.models import FlowModel, MeanModel, train  # noqa: E402

CFG = CliffConfig(gust=0.6)


def test_step_is_deterministic_given_seed():
    s, a, _ = collect_transitions(CFG, 1000, seed=1)
    out1 = step(s, a, CFG, torch.Generator().manual_seed(7))
    out2 = step(s, a, CFG, torch.Generator().manual_seed(7))
    assert torch.equal(out1, out2)


def test_gust_statistics_in_zone():
    n = 100_000
    s = torch.tensor([[4.0, 1.0]]).expand(n, 2)
    a = torch.tensor([[1.0, 0.0]]).expand(n, 2)
    dy = step(s, a, CFG, torch.Generator().manual_seed(0))[:, 1] - 1.0
    assert abs(dy.mean().item()) < 0.01  # symmetric: mean push is 0
    assert abs(dy.std().item() - CFG.gust) < 0.01
    assert torch.allclose(dy.abs(), torch.tensor(CFG.gust), atol=1e-5)  # two modes only: +/- gust


def test_no_gust_outside_zone_and_mean_dynamics():
    s = torch.tensor([[-0.5, 0.0], [9.0, 1.0]])
    a = torch.tensor([[1.0, 0.0], [0.5, 0.5]])
    assert torch.allclose(step(s, a, CFG), s + a)
    s = torch.tensor([[4.0, 1.0]])
    assert torch.allclose(step(s, a[:1], CFG, stochastic=False), torch.tensor([[5.0, 1.0]]))


def test_pit_is_absorbing():
    s = torch.tensor([[5.0, -1.0]])
    assert in_pit(s, CFG).item()
    assert torch.equal(step(s, torch.tensor([[0.0, 1.0]]), CFG), s)


def test_action_clip_keeps_direction():
    a = clip_action(torch.tensor([[3.0, 4.0], [0.3, 0.4]]), 1.0)
    assert torch.allclose(a, torch.tensor([[0.6, 0.8], [0.3, 0.4]]))


def test_cem_finds_quadratic_minimum():
    target = torch.tensor([[0.5, -1.0], [1.5, 0.2], [-0.7, 0.0]])
    best = cem(lambda x: ((x - target) ** 2).sum((1, 2)), 3, 2, n_iters=15,
               generator=torch.Generator().manual_seed(0))
    assert torch.allclose(best, target, atol=0.05)


def test_model_shapes():
    s, a = torch.zeros(7, 2), torch.zeros(7, 2)
    assert MeanModel(CFG)(s, a).shape == (7, 2)
    assert FlowModel(CFG).sample(s, a).shape == (7, 2)


def test_mse_learns_mean_flow_keeps_both_modes():
    """The core claim on one fixed state on the bridge: next y is y +/- gust.
    MSE should predict the middle (a y-change of ~0, a state that never happens);
    flow matching should put about half its samples near each mode."""
    n = 4096
    s = torch.tensor([[4.0, 1.0]]).expand(n, 2).clone()
    a = torch.tensor([[1.0, 0.0]]).expand(n, 2).clone()
    s_next = step(s, a, CFG, torch.Generator().manual_seed(0))

    mse = MeanModel(CFG, hidden=64, depth=2)
    train(mse, s, a, s_next, steps=800, batch=256, lr=3e-3, seed=0)
    dy_mse = mse(s[:1], a[:1])[0, 1].item()
    assert abs(dy_mse) < 0.1

    flow = FlowModel(CFG, hidden=128, depth=3)
    train(flow, s, a, s_next, steps=2000, batch=256, lr=2e-3, seed=0)
    dy = flow.sample(s, a, n_steps=20, generator=torch.Generator().manual_seed(1))[:, 1]
    up, down = (dy > 0).float().mean().item(), (dy < 0).float().mean().item()
    assert 0.35 < up < 0.65 and 0.35 < down < 0.65
    assert (dy.abs() > 0.3).float().mean().item() > 0.85  # few samples in the (impossible) middle
