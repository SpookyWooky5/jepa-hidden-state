"""TwoRoom with exogenous drift: the official LeWM benchmark environment plus a random "current".

Runs in the LeWM venv (needs stable-worldmodel 0.1.0). Importing this module registers the gym id
`swm/TwoRoomDrift-v1`, which takes the drift settings as keyword arguments, e.g. through
stable-worldmodel's `World(env_name="swm/TwoRoomDrift-v1", drift_mode="random_sign", drift_strength=2.0)`.

After every agent action, a displacement d_t is added to the agent's intended next position, *before*
wall and border collisions are resolved, so walls block drift just as they block the agent.
The agent moves `speed` = 5 px per env step; strengths below are in px per env step.

Modes (all along the y axis, i.e. parallel to the central wall, so drift slides the agent along the
wall and can push it off the door):
    none                 no drift
    constant             +strength every step (deterministic bias; a model can learn it exactly)
    random_sign          +strength or -strength, fresh coin every step (multimodal, zero mean)
    random_sign_episode  one coin per episode, then that push every step (zero mean over episodes,
                         persistent within one; the 3-frame history can in principle reveal it)
    gaussian             N(0, strength^2) every step
    episode_noisy        strength * (one coin per episode) + N(0, noise^2) every step: a hidden
                         per-episode push that has to be *inferred* over several steps, because the
                         per-step noise hides it (used for the filter oracle and the history experiments)
Region:
    all                  drift everywhere
    door                 drift only within `door_band` px of the central wall, so the risk depends on
                         the route (see docs/background.md, Section 6.1)
"""

import gymnasium as gym
import numpy as np
import torch
from stable_worldmodel.envs.two_room.env import TwoRoomEnv

MODES = ("none", "constant", "random_sign", "random_sign_episode", "gaussian", "episode_noisy")
REGIONS = ("all", "door")


class TwoRoomDriftEnv(TwoRoomEnv):
    def __init__(
        self,
        drift_mode: str = "none",
        drift_strength: float = 0.0,
        drift_region: str = "all",
        door_band: float = 30.0,
        drift_noise: float = 0.0,
        **kwargs,
    ):
        assert drift_mode in MODES, drift_mode
        assert drift_region in REGIONS, drift_region
        super().__init__(**kwargs)
        self.drift_mode = drift_mode
        self.drift_strength = float(drift_strength)
        self.drift_region = drift_region
        self.door_band = float(door_band)
        self.drift_noise = float(drift_noise)
        # Optional dedicated generator for the drift. Eval scripts set one per env so drift is
        # reproducible even when the world is reset without a seed (World.evaluate does that).
        self.drift_rng = None
        self._episode_sign = 1.0
        self.last_drift = np.zeros(2, dtype=np.float32)

    def reset(self, seed=None, options=None):
        out = super().reset(seed=seed, options=options)  # seeds self.np_random
        self._episode_sign = float(self._rng().choice([-1.0, 1.0]))
        self.last_drift = np.zeros(2, dtype=np.float32)
        return out

    @property
    def true_sign(self) -> float:
        """Sign of the mean drift this episode: +1 for constant drift (always +s), the episode's
        draw for the per-episode modes, 0 when the drift has no fixed sign. This is what the
        sign-input model and the per-sign analysis must use; _episode_sign is drawn at every reset
        even in modes that ignore it."""
        if self.drift_mode == "constant":
            return 1.0
        if self.drift_mode in ("random_sign_episode", "episode_noisy"):
            return self._episode_sign
        return 0.0

    def _rng(self):
        return self.drift_rng if self.drift_rng is not None else self.np_random

    def sample_drift(self, pos: torch.Tensor) -> float:
        """The y-displacement for one env step at agent position `pos` (px)."""
        if self.drift_mode == "none" or self.drift_strength == 0.0:
            return 0.0
        if self.drift_region == "door" and abs(float(pos[0]) - self.WALL_CENTER) > self.door_band:
            return 0.0
        s = self.drift_strength
        if self.drift_mode == "constant":
            return s
        if self.drift_mode == "random_sign":
            return s * float(self._rng().choice([-1.0, 1.0]))
        if self.drift_mode == "random_sign_episode":
            return s * self._episode_sign
        if self.drift_mode == "episode_noisy":
            return s * self._episode_sign + self.drift_noise * float(self._rng().standard_normal())
        return s * float(self._rng().standard_normal())  # gaussian

    def step(self, action):
        action_t = torch.clamp(torch.as_tensor(action, dtype=torch.float32), -1.0, 1.0)
        speed = float(self.variation_space["agent"]["speed"].value.item())
        dy = self.sample_drift(self.agent_position)
        drift = torch.tensor([0.0, dy], dtype=torch.float32)
        self.last_drift = drift.numpy()
        pos_next = self.agent_position + action_t * speed + drift
        self.agent_position = self._apply_collisions(self.agent_position, pos_next)

        # Same bookkeeping as TwoRoomEnv.step.
        dist = float(torch.norm(self.agent_position - self.target_position))
        obs = self._get_obs()
        info = self._get_info()
        info["distance_to_target"] = dist
        info["drift"] = self.last_drift
        info["episode_sign"] = np.float32(self.true_sign)
        return obs, 0.0, dist < 16.0, False, info


if "swm/TwoRoomDrift-v1" not in gym.registry:
    gym.register(id="swm/TwoRoomDrift-v1", entry_point="envs.two_room_drift:TwoRoomDriftEnv")
