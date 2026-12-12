"""Combine several seeds of the cliff toy into the figures used in the README.

    python -m toy.aggregate runs/toy/*-seed*

Writes figures/toy_success_vs_gust.png (mean over seeds, with error bars),
copies the prediction and trajectory figures from the first run, and writes results/toy_summary.json.
"""

import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .cliff_env import CliffConfig  # noqa: E402
from .figures import COLORS, LABELS  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ORDER = ["oracle", "flow", "oracle_mean", "mse", "random"]


def main(run_dirs: list[Path]):
    summaries = [json.loads((d / "summary.json").read_text()) for d in run_dirs]
    gusts = sorted({g for s in summaries for g in s}, key=float)
    # success[kind][gust] = list over seeds
    success = {k: {g: [s[g][k]["success"] for s in summaries if g in s] for g in gusts} for k in ORDER}

    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    xs = [float(g) for g in gusts]
    for k in ORDER:
        mean = [np.mean(success[k][g]) for g in gusts]
        # Error bar: spread across seeds (std). With one seed there is no bar.
        err = [np.std(success[k][g]) if len(success[k][g]) > 1 else 0 for g in gusts]
        ls = "--" if k.startswith("oracle") else "-"
        ax.errorbar(xs, mean, yerr=err, fmt=ls, marker="o", capsize=3, color=COLORS[k], label=LABELS[k])
    pit = abs(CliffConfig().pit_y)
    ax.axvline(pit, color="k", lw=0.8, ls=":")
    ax.text(pit + 0.01, 0.03, "one gust can push\na centred agent\ninto the pit", fontsize=8)
    ax.set_xlabel("gust strength (randomness of the drift)")
    ax.set_ylabel("planning success rate")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(fontsize=8, loc="lower left")
    n_eps = json.loads((run_dirs[0] / "config.json").read_text())["args"]["episodes"]
    ax.set_title(f"Cliff toy: success vs drift randomness\n(mean ± std over {len(run_dirs)} seeds, "
                 f"{n_eps} episodes each)", fontsize=10)
    fig.tight_layout()
    out_dir = ROOT / "figures"
    out_dir.mkdir(exist_ok=True)
    fig.savefig(out_dir / "toy_success_vs_gust.png", dpi=150)
    plt.close(fig)

    for name in ("toy_prediction.png", "toy_trajectories.png"):
        src = run_dirs[0] / "figures" / name
        if src.exists():
            shutil.copy(src, out_dir / name)

    table = {g: {k: {"mean": float(np.mean(success[k][g])), "std": float(np.std(success[k][g])),
                     "per_seed": success[k][g]} for k in ORDER} for g in gusts}
    out = {"runs": [d.name for d in run_dirs], "success": table}
    (ROOT / "results" / "toy_summary.json").write_text(json.dumps(out, indent=2))

    print("success rate, mean ± std over seeds")
    print(f"{'gust':>5} " + " ".join(f"{k:>13}" for k in ORDER))
    for g in gusts:
        print(f"{g:>5} " + " ".join(f"{table[g][k]['mean']:6.2f}±{table[g][k]['std']:.2f}" for k in ORDER))


if __name__ == "__main__":
    dirs = sorted(Path(p) for p in sys.argv[1:] if (Path(p) / "summary.json").exists())
    if not dirs:
        sys.exit(__doc__)
    main(dirs)
