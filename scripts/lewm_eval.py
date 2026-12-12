"""Evaluate planners on TwoRoom with exogenous drift. Run in the LeWM venv:

    export STABLEWM_HOME=~/.stable-wm
    python scripts/lewm_eval.py --policy lewm --drift-mode random_sign --drift-strength 2

Adapted from LeWM's eval.py (github.com/lucas-maes/le-wm, MIT licence, (c) 2026 Lucas Maes) and its
config/eval/tworoom.yaml + solver/cem.yaml. Kept identical: start/goal sampling from the dataset
(seed 42, goal 25 dataset steps ahead), eval budget 50 env steps, CEM with 300 samples / 30
iterations / top 30, plan of 5 blocks x 5 env steps executed fully before replanning.
Changed: the env is swm/TwoRoomDrift-v1 with drift settings; extra policies (oracle, oracle_mean);
results are appended as one JSON line per run to --out.

Policies: lewm (released checkpoint, or --checkpoint), oracle, oracle_mean, filter, filter_mean, random.

Planner for lewm (--planner):
  latent (default since the robustness pass): planning/latent_policy.py, our batched re-implementation
         of the same CEM, which can also use frame history (--history) and replan more often (--receding).
  swm    stable-worldmodel's WorldModelPolicy + CEMSolver, as in LeWM's eval.py (used for sweep1 and
         the first fine-tune results). Always 1 frame of history, replans every 25 steps.
Drift is reproducible: each env gets its own drift generator seeded with (seed, env index).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import stable_pretraining as spt  # noqa: E402
import stable_worldmodel as swm  # noqa: E402
import torch  # noqa: E402
from sklearn import preprocessing  # noqa: E402
from torchvision.transforms import v2 as transforms  # noqa: E402

import envs.two_room_drift  # noqa: E402,F401  (registers swm/TwoRoomDrift-v1)
from planning.latent_policy import LatentCEMPolicy  # noqa: E402
from planning.oracle_two_room import OraclePolicy  # noqa: E402

IMG = 224
HORIZON, RECEDING, BLOCK = 5, 5, 5
NUM_EVAL, GOAL_OFFSET, BUDGET = 50, 25, 50


def img_transform():
    return transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(**spt.data.dataset_stats.ImageNet),
        transforms.Resize(size=IMG),
    ])


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy", default="lewm",
                   choices=["lewm", "oracle", "oracle_mean", "filter", "filter_mean", "random"])
    p.add_argument("--planner", default="latent", choices=["latent", "swm"])
    p.add_argument("--history", type=int, default=1, help="frames of history given to LeWM (latent planner)")
    p.add_argument("--receding", type=int, default=25, help="env steps executed before replanning")
    p.add_argument("--context", default="none", choices=["none", "sign"],
                   help="sign: pass the true episode drift sign to a context-conditioned model")
    p.add_argument("--drift-noise", type=float, default=0.0)
    p.add_argument("--cost", default="final", choices=["final", "all"],
                   help="final: distance after the last block (LeWM); all: summed over blocks (for --receding 5)")
    p.add_argument("--oracle-device", default="cuda", help="device for the oracle/filter planners")
    p.add_argument("--checkpoint", default="tworoom", help="name under $STABLEWM_HOME/checkpoints")
    p.add_argument("--drift-mode", default="none")
    p.add_argument("--drift-strength", type=float, default=0.0)
    p.add_argument("--drift-region", default="all")
    p.add_argument("--num-eval", type=int, default=NUM_EVAL)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--video", default=None, help="folder for per-episode videos (optional)")
    p.add_argument("--out", default=str(ROOT / "results" / "lewm_drift.jsonl"))
    p.add_argument("--tag", default="")
    return p.parse_args()


def main():
    a = parse()
    world = swm.World(
        env_name="swm/TwoRoomDrift-v1", num_envs=a.num_eval, image_shape=(IMG, IMG),
        max_episode_steps=2 * BUDGET,
        drift_mode=a.drift_mode, drift_strength=a.drift_strength, drift_region=a.drift_region,
        drift_noise=a.drift_noise,
    )
    for i, e in enumerate(world.envs.envs):
        e.unwrapped.drift_rng = np.random.default_rng([a.seed, i])
    dataset = swm.data.HDF5Dataset("tworoom", keys_to_cache=["action", "proprio"],
                                   cache_dir=Path(swm.data.utils.get_cache_dir()))

    # Same normalisation as eval.py: standardise actions and proprio with dataset statistics.
    process = {}
    for col in ["action", "proprio"]:
        data = dataset.get_col_data(col)
        process[col] = preprocessing.StandardScaler().fit(data[~np.isnan(data).any(axis=1)])
        if col != "action":
            process[f"goal_{col}"] = process[col]

    if a.policy == "lewm" and a.planner == "latent":
        from scripts.context_model import load_model  # handles context-conditioned checkpoints too
        model = load_model(a.checkpoint).to("cuda").eval()
        model.requires_grad_(False)
        ctx = (lambda env: float(env.true_sign)) if a.context == "sign" else None
        policy = LatentCEMPolicy(model, process["action"], horizon=HORIZON, action_block=BLOCK,
                                 receding=a.receding, history=a.history, seed=a.seed, context_fn=ctx,
                                 cost=a.cost)
    elif a.policy == "lewm":
        model = swm.wm.utils.load_pretrained(a.checkpoint).to("cuda").eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        solver = swm.solver.CEMSolver(model=model, batch_size=1, num_samples=300, var_scale=1.0,
                                      n_steps=30, topk=30, device="cuda", seed=a.seed)
        policy = swm.policy.WorldModelPolicy(
            solver=solver,
            config=swm.PlanConfig(horizon=HORIZON, receding_horizon=RECEDING, action_block=BLOCK),
            process=process, transform={"pixels": img_transform(), "goal": img_transform()},
        )
    elif a.policy == "random":
        policy = swm.policy.RandomPolicy()
    else:
        policy = OraclePolicy(kind=a.policy, horizon=HORIZON, action_block=BLOCK, seed=a.seed,
                              receding=a.receding, device=a.oracle_device, cost=a.cost)

    # Start/goal sampling copied from eval.py.
    col = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_col, step_col = dataset.get_col_data(col), dataset.get_col_data("step_idx")
    ep_ids = np.unique(ep_col)
    ep_len = {e: np.max(step_col[ep_col == e]) + 1 for e in ep_ids}
    max_start = np.array([ep_len[e] - GOAL_OFFSET - 1 for e in ep_col])
    valid = np.nonzero(step_col <= max_start)[0]
    g = np.random.default_rng(a.seed)
    rows = np.sort(valid[g.choice(len(valid) - 1, size=a.num_eval, replace=False)])
    rowdata = dataset.get_row_data(rows)

    world.set_policy(policy)
    t0 = time.time()
    metrics = world.evaluate(
        dataset=dataset, start_steps=rowdata["step_idx"].tolist(), goal_offset=GOAL_OFFSET,
        eval_budget=BUDGET, episodes_idx=rowdata[col].tolist(),
        callables=[{"method": "_set_state", "args": {"state": {"value": "proprio"}}},
                   {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_proprio"}}}],
        video=a.video,
    )
    record = {
        "tag": a.tag, "policy": a.policy, "checkpoint": a.checkpoint if a.policy == "lewm" else None,
        "drift_mode": a.drift_mode, "drift_strength": a.drift_strength, "drift_region": a.drift_region,
        "drift_noise": a.drift_noise, "planner": a.planner if a.policy == "lewm" else None,
        "history": a.history, "receding": a.receding, "cost": a.cost, "context": a.context,
        "episode_signs": [float(e.unwrapped.true_sign) for e in world.envs.envs],
        "sign_trace": getattr(policy, "sign_trace", None),
        "plan_seconds": round(getattr(policy, "plan_seconds", 0.0), 1),
        "num_eval": a.num_eval, "seed": a.seed, "seconds": round(time.time() - t0, 1),
        "success_rate": float(metrics["success_rate"]) / 100.0,  # World reports percent
        "metrics": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in metrics.items()},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(record, default=float) + "\n")
    print(f"{a.policy:12s} {a.checkpoint if a.policy == 'lewm' else '':16s} hist={a.history} "
          f"rec={a.receding:<2d} cost={a.cost:5s} {a.drift_mode:20s} s={a.drift_strength:<4} n={a.drift_noise:<4} region={a.drift_region:5s} "
          f"success={record['success_rate']:.2f}  ({record['seconds']:.0f}s, planning {record['plan_seconds']:.0f}s)")


if __name__ == "__main__":
    main()
