"""Bar chart + markdown table of TwoRoom drift results from results/lewm_drift.jsonl.

    python scripts/lewm_figures.py [--tag sweep1]

Uses the latest record for each (policy, mode, strength, region). Writes figures/lewm_drift.png and
prints a markdown table for docs/details.md.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
POLICIES = ["oracle", "oracle_mean", "lewm", "random"]
COLORS = {"oracle": "#3a7d44", "oracle_mean": "#e09f3e", "lewm": "#d1495b", "random": "#8d8d8d"}
LABELS = {"oracle": "true sim, sampled", "oracle_mean": "true mean dynamics", "lewm": "LeWM (released)",
          "random": "random"}


def setting_name(r):
    if r["drift_mode"] == "none":
        return "none"
    region = " @door" if r["drift_region"] == "door" else ""
    return f"{r['drift_mode']} {r['drift_strength']:g}{region}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default=None)
    p.add_argument("--in", dest="inp", default=str(ROOT / "results" / "lewm_drift.jsonl"))
    p.add_argument("--out", default=str(ROOT / "figures" / "lewm_drift.png"))
    a = p.parse_args()
    recs = [json.loads(line) for line in open(a.inp)]
    if a.tag:
        recs = [r for r in recs if r.get("tag") == a.tag]
    table, order = {}, []
    for r in recs:
        s = setting_name(r)
        if s not in order:
            order.append(s)
        table[(s, r["policy"])] = r["success_rate"]

    fig, ax = plt.subplots(figsize=(max(7, 1.15 * len(order)), 4.2))
    w = 0.8 / len(POLICIES)
    x = np.arange(len(order))
    for i, pol in enumerate(POLICIES):
        ys = [table.get((s, pol), np.nan) for s in order]
        ax.bar(x + (i - 1.5) * w, ys, w, color=COLORS[pol], label=LABELS[pol])
    ax.set_xticks(x, order, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("success rate (50 episodes)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    ax.set_title("TwoRoom with exogenous drift (strength in px per env step; agent moves 5 px/step)",
                 fontsize=9, pad=28)
    fig.tight_layout()
    Path(a.out).parent.mkdir(exist_ok=True)
    fig.savefig(a.out, dpi=150)

    print("| drift setting | " + " | ".join(LABELS[p] for p in POLICIES) + " |")
    print("|---" * (len(POLICIES) + 1) + "|")
    for s in order:
        cells = [f"{table[(s, p)]:.2f}" if (s, p) in table else "-" for p in POLICIES]
        print(f"| {s} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
