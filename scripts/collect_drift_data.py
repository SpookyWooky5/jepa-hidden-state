"""Make a TwoRoom training set *with* drift by replaying recorded episodes in the drift env.

    python scripts/collect_drift_data.py --drift-mode random_sign --drift-strength 4 --episodes 1500

For each of the first N episodes of the original LeWM dataset (tworoom.h5): start the agent where
the recorded episode started, then apply the recorded actions one by one in TwoRoomDriftEnv and
render every frame. The actions are the same as in LeWM's training data; only the drift is new, so
any difference in what the model learns comes from the drift.

Writes $STABLEWM_HOME/datasets/<name>.h5 with the columns LeWM's training config loads
(pixels, action, proprio) plus bookkeeping columns.
"""

import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import stable_worldmodel as swm  # noqa: E402
from stable_worldmodel.data.formats.hdf5 import HDF5Writer  # noqa: E402

from envs.two_room_drift import TwoRoomDriftEnv  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--drift-mode", default="none")
    p.add_argument("--drift-strength", type=float, default=0.0)
    p.add_argument("--drift-region", default="all")
    p.add_argument("--drift-noise", type=float, default=0.0, help="per-step noise std (episode_noisy)")
    p.add_argument("--episodes", type=int, default=1500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", default=None)
    a = p.parse_args()
    name = a.name or (f"tworoom_{a.drift_mode}{a.drift_strength:g}"
                      f"{f'n{a.drift_noise:g}' if a.drift_noise else ''}{'_door' if a.drift_region == 'door' else ''}")
    data_dir = Path(swm.data.utils.get_cache_dir()) / "datasets"
    src = h5py.File(data_dir / "tworoom.h5", "r")
    ep_len, ep_off = src["ep_len"][:], src["ep_offset"][:]

    env = TwoRoomDriftEnv(drift_mode=a.drift_mode, drift_strength=a.drift_strength, drift_region=a.drift_region,
                          drift_noise=a.drift_noise)
    t0 = time.time()
    with HDF5Writer(data_dir / f"{name}.h5", mode="overwrite") as w:
        for e in range(a.episodes):
            o, n = int(ep_off[e]), int(ep_len[e])
            actions = src["action"][o:o + n]
            env.reset(seed=a.seed * 1_000_003 + e)
            env._set_state(src["proprio"][o])
            env._set_goal_state(src["pos_target"][o])
            pix, prop, act, drift = [], [], [], []
            for t in range(n):
                pix.append(env.render())
                prop.append(env.agent_position.numpy().copy())
                act.append(actions[t])
                if t < n - 1:  # the last row's action is not applied (matches the original layout)
                    _, _, _, _, info = env.step(np.nan_to_num(actions[t]))
                    drift.append(info["drift"])
                else:
                    drift.append(np.zeros(2, dtype=np.float32))
            w.write_episode({
                "pixels": pix, "action": act, "proprio": prop, "pos_agent": prop,
                "pos_target": [src["pos_target"][o]] * n, "drift": drift,
                "ep_idx": [e] * n, "step_idx": list(range(n)),
                # hidden per-episode parameter, kept for the probes and the sign-as-input model
                "episode_sign": [np.float32(env._episode_sign)] * n,
            })
            if (e + 1) % 100 == 0:
                print(f"{e + 1}/{a.episodes} episodes  ({time.time() - t0:.0f}s)", flush=True)
    print(f"wrote {data_dir / (name + '.h5')}")


if __name__ == "__main__":
    main()
