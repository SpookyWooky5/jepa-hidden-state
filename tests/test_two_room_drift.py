"""Tests for the TwoRoom drift environment. Run in the LeWM venv; skipped where stable-worldmodel is missing."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stable_worldmodel")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from envs.two_room_drift import TwoRoomDriftEnv  # noqa: E402


def drifts(mode, strength, n_steps=400, seed=0, region="all", episodes=1):
    out = []
    for ep in range(episodes):
        env = TwoRoomDriftEnv(drift_mode=mode, drift_strength=strength, drift_region=region)
        env.reset(seed=seed + ep)
        for _ in range(n_steps):
            # Stand still in the middle of the left room, away from walls, so drift is never clipped.
            env.agent_position[:] = 60.0
            _, _, _, _, info = env.step(np.zeros(2, dtype=np.float32))
            out.append(info["drift"][1])
    return np.array(out)


def test_none_and_constant():
    assert np.all(drifts("none", 3.0) == 0)
    assert np.allclose(drifts("constant", 2.0), 2.0)


def test_random_sign_is_two_valued_zero_mean():
    d = drifts("random_sign", 2.0, n_steps=4000)
    assert set(np.unique(d)) == {-2.0, 2.0}
    assert abs(d.mean()) < 0.1


def test_gaussian_stats():
    d = drifts("gaussian", 2.0, n_steps=4000)
    assert abs(d.mean()) < 0.1 and abs(d.std() - 2.0) < 0.1


def test_episode_sign_is_constant_within_episode_and_varies_across():
    d = drifts("random_sign_episode", 2.0, n_steps=50, episodes=20).reshape(20, 50)
    assert np.all(d == d[:, :1])
    assert len(np.unique(d[:, 0])) == 2


def test_door_region_only_near_wall():
    assert np.all(drifts("constant", 2.0, region="door") == 0)  # agent at x = 60, wall at x = 112


def test_seeded_determinism():
    assert np.array_equal(drifts("random_sign", 2.0, seed=3), drifts("random_sign", 2.0, seed=3))


def test_wall_blocks_drift():
    env = TwoRoomDriftEnv(drift_mode="constant", drift_strength=5.0)
    env.reset(seed=0)
    lo, hi = env.BORDER_SIZE, env.IMG_SIZE - env.BORDER_SIZE
    for _ in range(100):
        env.step(np.zeros(2, dtype=np.float32))
    assert lo <= float(env.agent_position[1]) <= hi


def test_oracle_simulator_matches_env():
    """The batched torch simulator used by the oracle must reproduce the real env, walls included."""
    import torch

    from planning.oracle_two_room import env_params, step

    rng = np.random.default_rng(0)
    for seed in range(5):
        env = TwoRoomDriftEnv(drift_mode="constant", drift_strength=1.5)
        env.reset(seed=seed)
        p = env_params(env)
        pos = torch.as_tensor(env.agent_position).clone()
        for _ in range(200):
            a = rng.uniform(-1, 1, size=2).astype(np.float32)
            env.step(a)
            pos = step(pos.unsqueeze(0), torch.as_tensor(a).unsqueeze(0), p)[0]
            assert torch.allclose(pos, env.agent_position, atol=1e-3), (seed, pos, env.agent_position)


def test_episode_noisy_stats():
    env = TwoRoomDriftEnv(drift_mode="episode_noisy", drift_strength=2.0, drift_noise=2.0)
    env.reset(seed=3)
    d = np.array([env.sample_drift(env.agent_position) for _ in range(4000)])
    assert abs(d.mean() - 2.0 * env._episode_sign) < 0.15 and abs(d.std() - 2.0) < 0.15


def test_sign_filter_converges_to_true_sign():
    from planning.oracle_two_room import SignFilter, env_params
    correct, early = 0, []
    for seed in range(40):
        env = TwoRoomDriftEnv(drift_mode="episode_noisy", drift_strength=2.0, drift_noise=2.0)
        env.reset(seed=seed)
        f = SignFilter(env_params(env))
        rng = np.random.default_rng(seed)
        for t in range(25):
            a = rng.uniform(-1, 1, 2).astype(np.float32)
            prev = np.asarray(env.agent_position, dtype=np.float64).copy()
            env.step(a)
            f.update(prev, a, np.asarray(env.agent_position, dtype=np.float64))
            if t == 0:
                early.append(f.p_plus)
        correct += (f.p_plus > 0.5) == (env._episode_sign > 0)
    assert correct >= 39                       # 25 noisy steps: almost always certain
    assert np.mean(np.abs(np.array(early) - 0.5)) < 0.45  # one step: still uncertain on average
