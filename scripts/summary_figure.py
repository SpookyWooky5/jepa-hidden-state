"""The README's summary figure (figures/summary.png), computed from results/lewm_drift.jsonl.

Left: released LeWM under drift, executing its 25-step plan open loop (LeWM's protocol) vs replanning
      every 5 steps. Eval seed 42 only (the replanning runs exist only for that seed), so every bar is
      the same 50 episodes. Replanning uses 3 frames of history, except zero-mean drift (only run with 1).
Right: the hidden-sign experiment (episode_noisy drift): planners with the true simulator vs LeWM
      variants; error bars = std over 3 fine-tune seeds.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = [json.loads(l) for l in open(ROOT / "results/lewm_drift.jsonl")]
R = [r for r in R if r.get("tag") == "phase2" and not r.get("invalid")]

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
C_SIM, C_LEWM = "#257de0", "#f47230"  # categorical slots 1, 2


def sel(**kw):
    out = []
    for r in R:
        if all((r.get(k) in v) if isinstance(v, tuple) else r.get(k) == v for k, v in kw.items()):
            out.append(r["success_rate"])
    return out


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)


fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.15]})

# ---- left: replanning
drifts = [("none", 0.0, "no drift"), ("random_sign", 4.0, "zero-mean\n(±4 every step)"),
          ("constant", 2.0, "constant\n(+2)"), ("random_sign_episode", 2.0, "hidden sign\n(±2 per episode)")]
open_loop, replan = [], []
for mode, s, _ in drifts:
    ol = sel(policy="lewm", checkpoint="tworoom", drift_mode=mode, drift_strength=s, receding=25,
             cost="final", seed=42)
    rp = (sel(policy="lewm", checkpoint="tworoom", drift_mode=mode, drift_strength=s, receding=5, cost="all",
              seed=42, history=3)
          or sel(policy="lewm", checkpoint="tworoom", drift_mode=mode, drift_strength=s, receding=5, cost="all",
                 seed=42, history=1))
    assert len(ol) == 1 and len(rp) == 1, (mode, ol, rp)
    open_loop.append(ol[0]); replan.append(rp[0])
x = np.arange(len(drifts)); w = 0.36
b1 = a1.bar(x - w / 2 - 0.01, open_loop, w, color=C_LEWM, alpha=0.45, label="execute 25 steps (LeWM protocol)")
b2 = a1.bar(x + w / 2 + 0.01, replan, w, color=C_LEWM, label="replan every 5 steps")
for bars in (b1, b2):
    for b in bars:
        a1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{b.get_height():.2f}",
                ha="center", va="bottom", fontsize=8, color=INK)
a1.set_xticks(x, [d[2] for d in drifts]); a1.set_ylim(0, 1.08)
a1.set_ylabel("success rate (same 50 episodes, eval seed 42)", color=INK2, fontsize=9)
a1.yaxis.grid(True, color=GRID, lw=0.8); a1.set_axisbelow(True)
a1.set_title("Released LeWM: replanning absorbs drift", color=INK, fontsize=11, loc="left")
a1.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=INK2)
style(a1)

# ---- right: three-way gap
EPN = dict(drift_mode="episode_noisy", drift_strength=2.0, receding=5, cost="all", seed=42)
rows = [
    ("simulator, knows the sign (oracle)", sel(policy="oracle", **EPN), C_SIM),
    ("simulator, infers the sign (filter)", sel(policy="filter", **EPN), C_SIM),
    ("simulator, ignores the drift", sel(policy="oracle_mean", **EPN), C_SIM),
    ("LeWM fine-tuned, no-drift data", sel(policy="lewm", checkpoint=("pft_none_s0", "pft_none_s1", "pft_none_s2"), history=3, **EPN), C_LEWM),
    ("LeWM fine-tuned, drift data", sel(policy="lewm", checkpoint=("pft_epn_s0", "pft_epn_s1", "pft_epn_s2"), history=3, **EPN), C_LEWM),
    ("LeWM fine-tuned, given the true sign", sel(policy="lewm", checkpoint=("pft_epnsign_s0", "pft_epnsign_s1", "pft_epnsign_s2"), history=3, **EPN), C_LEWM),
    ("LeWM released", sel(policy="lewm", checkpoint="tworoom", history=3, **EPN), C_LEWM),
    ("random actions", sel(policy="random", **EPN), AXIS),
]
y = np.arange(len(rows))[::-1]
for yi, (name, v, c) in zip(y, rows):
    m = np.mean(v); e = np.std(v, ddof=1) if len(v) > 1 else 0
    a2.barh(yi, m, 0.62, color=c, xerr=e if e else None, error_kw=dict(ecolor=INK2, lw=1, capsize=3))
    a2.text(m + (e or 0) + 0.015, yi, f"{m:.2f}" + (f" ± {e:.2f}" if e else ""), va="center", fontsize=8, color=INK)
a2.set_yticks(y, [r[0] for r in rows]); a2.set_xlim(0, 1.18)
a2.set_xlabel("success rate (50 episodes; ± = std over 3 fine-tune seeds)", color=INK2, fontsize=9)
a2.xaxis.grid(True, color=GRID, lw=0.8); a2.set_axisbelow(True)
a2.set_title("Hidden per-episode sign: the gap is model error", color=INK, fontsize=11, loc="left")
from matplotlib.patches import Patch
a2.legend(handles=[Patch(color=C_SIM, label="true simulator"), Patch(color=C_LEWM, label="LeWM (history 3)")],
          frameon=False, fontsize=8, loc="lower right", labelcolor=INK2)
style(a2)

fig.tight_layout()
fig.savefig(ROOT / "figures/summary.png", dpi=160)
print("wrote figures/summary.png")
