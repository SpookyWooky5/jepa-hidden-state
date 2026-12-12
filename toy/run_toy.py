"""Cliff-bridge toy, end to end: collect data, train both models, evaluate all planners, make figures.

    python -m toy.run_toy --tiny            # ~1-2 min smoke run
    python -m toy.run_toy                   # full run used for the figures

For each gust strength: collect random transitions, train a MeanModel (MSE) and a FlowModel
(flow matching) on them, then run MPC episodes with every planner in toy.planners.KINDS.
Results go to runs/toy/<timestamp>-seed<seed>/: config, metrics, per-step logs, figures/, viewer.html.
Combine several seeds into the repo's figures/ with `python -m toy.aggregate runs/toy/*seed*`.
"""

import argparse
import dataclasses
import functools
import json
import subprocess
import time
from pathlib import Path

import torch

from .cliff_env import CliffConfig, collect_transitions
from .models import FlowModel, MeanModel, train
from .planners import KINDS, PlanConfig, run_episode

ROOT = Path(__file__).resolve().parent.parent
print = functools.partial(print, flush=True)  # show progress live even when output goes to a file


def git_hash() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        if out.returncode != 0:
            return "uncommitted"
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gusts", type=float, nargs="+", default=[0.0, 0.2, 0.4, 0.6, 0.8])
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--n-data", type=int, default=200_000)
    p.add_argument("--train-steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--tiny", action="store_true", help="small everything, for a quick end-to-end check")
    a = p.parse_args()
    if a.tiny:
        a.gusts, a.episodes, a.n_data, a.train_steps = [0.0, 0.6], 10, 50_000, 1500
    return a


def main():
    args = parse_args()
    run_dir = ROOT / "runs" / "toy" / f"{time.strftime('%Y%m%d-%H%M%S')}-seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    pcfg = PlanConfig()
    config = {"args": vars(args), "plan": dataclasses.asdict(pcfg), "env": dataclasses.asdict(CliffConfig()),
              "git": git_hash()}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"run dir: {run_dir}  device: {args.device}")

    results = {}
    for gust in args.gusts:
        cfg = CliffConfig(gust=gust)
        print(f"\n=== gust {gust} ===")
        s, a, s_next = collect_transitions(cfg, args.n_data, seed=args.seed, device=args.device)
        models = {}
        for name, cls in [("mse", MeanModel), ("flow", FlowModel)]:
            t0 = time.time()
            m = cls(cfg).to(args.device)
            losses = train(m, s, a, s_next, args.train_steps, args.batch, args.lr, seed=args.seed)
            m.eval()
            models[name] = m
            print(f"  trained {name:4s}: final loss {sum(losses[-200:]) / 200:.4f}  ({time.time() - t0:.0f}s)")
            torch.save(m.state_dict(), run_dir / f"{name}_gust{gust}.pt")

        results[gust] = {}
        for kind in KINDS:
            t0 = time.time()
            # Episode seeds depend on the run seed, so different seeds also see different gusts.
            # (seed 0 keeps the seeds 10_000 + i used by the first run.)
            eps = [run_episode(kind, cfg, pcfg, models, seed=10_000 + 1000 * args.seed + i, device=args.device)
                   for i in range(args.episodes)]
            n = len(eps)
            rate = {o: sum(e["outcome"] == o for e in eps) / n for o in ("success", "fell", "timeout")}
            results[gust][kind] = {**rate, "episodes": eps}
            print(f"  {kind:12s} success {rate['success']:.2f}  fell {rate['fell']:.2f}  "
                  f"timeout {rate['timeout']:.2f}  ({time.time() - t0:.0f}s)")

    (run_dir / "results.json").write_text(json.dumps({str(g): r for g, r in results.items()}))
    summary = {str(g): {k: {o: v[o] for o in ("success", "fell", "timeout")} for k, v in r.items()}
               for g, r in results.items()}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    from .figures import make_all
    from .visualize import build

    make_all(run_dir, run_dir / "figures")
    viewer = build(run_dir)
    print(f"\nsaved: {run_dir}/summary.json, {run_dir}/figures/")
    print(f"viewer: {viewer}")


if __name__ == "__main__":
    main()
