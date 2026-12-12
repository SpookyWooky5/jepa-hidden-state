"""Figures for the cliff toy. Called at the end of run_toy, or alone:

    python -m toy.figures runs/toy/<timestamp>
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from .cliff_env import CliffConfig, step  # noqa: E402
from .models import FlowModel, MeanModel  # noqa: E402

COLORS = {"mse": "#d1495b", "flow": "#2e86ab", "oracle": "#3a7d44", "oracle_mean": "#e09f3e", "random": "#8d8d8d"}
LABELS = {
    "mse": "MSE model (LeWM-style)",
    "flow": "flow-matching model, sampled",
    "oracle": "true simulator, sampled",
    "oracle_mean": "true mean dynamics",
    "random": "random actions",
}
OUTCOME_COLORS = {"success": "#3a7d44", "fell": "#d1495b", "timeout": "#8d8d8d"}


def draw_map(ax, cfg: CliffConfig, ylim=(-2.0, 2.5)):
    x0, x1 = cfg.zone_x
    ax.axvspan(x0, x1, color="#cfe3f0", alpha=0.5, lw=0)
    ax.fill_between([x0, x1], ylim[0], cfg.pit_y, color="#3b3b3b", alpha=0.75, lw=0)
    ax.text((x0 + x1) / 2, (ylim[0] + cfg.pit_y) / 2, "pit", color="white", ha="center", va="center")
    ax.text((x0 + x1) / 2, ylim[1] - 0.25, f"gust zone: y ± {cfg.gust}", ha="center", va="top", fontsize=9)
    ax.plot(*cfg.start, "ko", ms=6)
    ax.plot(*cfg.goal, marker="*", color="gold", mec="k", ms=16)
    ax.set_xlim(cfg.bounds[0], cfg.bounds[1])
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")


def load_models(run_dir: Path, gust: float, cfg: CliffConfig):
    models = {}
    for name, cls in [("mse", MeanModel), ("flow", FlowModel)]:
        m = cls(cfg)
        m.load_state_dict(torch.load(run_dir / f"{name}_gust{gust}.pt", map_location="cpu"))
        models[name] = m.eval()
    return models


@torch.no_grad()
def fig_prediction(run_dir: Path, gust: float, out: Path):
    """What each model imagines when the agent walks straight along the pit edge."""
    cfg = CliffConfig(gust=gust)
    models = load_models(run_dir, gust, cfg)
    g = torch.Generator().manual_seed(0)
    n, h = 200, 8
    s0 = torch.tensor([[1.0, 0.0]]).expand(n, 2)
    a = torch.tensor([[1.0, 0.0]]).expand(n, 2)

    def rollout(fn):
        s, path = s0.clone(), [s0.clone()]
        for _ in range(h):
            s = fn(s)
            path.append(s)
        return torch.stack(path, 1)  # [n, h+1, 2]

    true = rollout(lambda s: step(s, a, cfg, g))
    flow = rollout(lambda s: s + models["flow"].sample(s, a, 20, g))
    mse = rollout(lambda s: s + models["mse"](s, a))

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), sharey=True)
    for ax, (title, paths, color) in zip(axes, [
        ("true world (200 sampled futures)", true, "k"),
        ("flow-matching model (200 samples)", flow, COLORS["flow"]),
        ("MSE model (its single prediction)", mse[:1], COLORS["mse"]),
    ]):
        draw_map(ax, cfg)
        jitter = torch.randn(paths.shape[0], 1, 2, generator=g) * 0.03  # separate overlapping lines
        for p in paths + jitter:
            ax.plot(p[:, 0], p[:, 1], color=color, alpha=0.08 if len(paths) > 1 else 1.0, lw=1.2 if len(paths) > 1 else 2.5)
        fell = (paths[:, -1, 1] < cfg.pit_y).float().mean().item()
        ax.set_title(f"{title}\nends in the pit: {fell:.0%}", fontsize=10)
    fig.suptitle("Action: walk straight right for 8 steps. The MSE model predicts the average future, "
                 "which never falls.", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_trajectories(results: dict, gust: float, out: Path):
    cfg = CliffConfig(gust=gust)
    kinds = ["mse", "oracle_mean", "flow", "oracle"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True, sharey=True)
    for ax, kind in zip(axes.flat, kinds):
        draw_map(ax, cfg)
        r = results[str(gust)][kind]
        for e in r["episodes"]:
            t = torch.tensor(e["traj"])
            ax.plot(t[:, 0], t[:, 1], color=OUTCOME_COLORS[e["outcome"]], alpha=0.35, lw=1.2)
            ax.plot(t[-1, 0], t[-1, 1], "o", color=OUTCOME_COLORS[e["outcome"]], ms=3)
        ax.set_title(f"{LABELS[kind]}: success {r['success']:.0%}, fell {r['fell']:.0%}", fontsize=10)
    fig.suptitle(f"Executed MPC trajectories, gust = {gust} (green success, red fell, grey timeout)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_success(results: dict, out: Path):
    gusts = sorted(float(g) for g in results)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for kind in ["oracle", "flow", "oracle_mean", "mse", "random"]:
        ys = [results[str(g)][kind]["success"] for g in gusts]
        ls = "--" if kind.startswith("oracle") else "-"
        ax.plot(gusts, ys, ls, marker="o", color=COLORS[kind], label=LABELS[kind])
    cfg = CliffConfig()
    ax.axvline(abs(cfg.pit_y), color="k", lw=0.8, ls=":")
    ax.text(abs(cfg.pit_y) + 0.01, 0.03, "one gust can push\na centred agent\ninto the pit", fontsize=8)
    ax.set_xlabel("gust strength (randomness of the drift)")
    ax.set_ylabel("planning success rate")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Cliff toy: success vs drift randomness", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def make_all(run_dir: Path, fig_dir: Path):
    fig_dir.mkdir(parents=True, exist_ok=True)
    results = json.loads((run_dir / "results.json").read_text())
    gusts = sorted(float(g) for g in results)
    # Show the trajectories and predictions at the strongest gust closest to 0.6.
    show = min(gusts, key=lambda g: abs(g - 0.6))
    fig_prediction(run_dir, show, fig_dir / "toy_prediction.png")
    fig_trajectories(results, show, fig_dir / "toy_trajectories.png")
    fig_success(results, fig_dir / "toy_success_vs_gust.png")


if __name__ == "__main__":
    rd = Path(sys.argv[1])
    make_all(rd, Path(__file__).resolve().parent.parent / "figures")
