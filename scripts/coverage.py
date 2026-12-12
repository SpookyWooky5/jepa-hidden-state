"""Step 1c: does drifted replay data cover more of the state space than drift-free replay data?

    python scripts/coverage.py tworoom_none0 tworoom_random_sign4 [tworoom_episode_noisy2n2]

Uses only the agent positions (no pixels). For each dataset: a 2-D occupancy histogram over the
224 x 224 frame (8 px bins), the number of bins visited, the entropy of the occupancy (higher = more
evenly spread), the fraction of samples within 12 px of the central wall or of the border (states
the recorded trajectories rarely visit), and the mean nearest-neighbour distance from each drifted
sample to the drift-free set (how far drift pushes the data from the original distribution).
Writes results/coverage.json and figures/coverage.png.
"""
import json
import os
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
home = Path(os.environ["STABLEWM_HOME"]) / "datasets"
names = sys.argv[1:]
bins = np.arange(0, 225, 8)
pos = {n: h5py.File(home / f"{n}.h5", "r")["pos_agent"][:] for n in names}
ref_tree = cKDTree(pos[names[0]][::5])
out, fig = {}, plt.figure(figsize=(4 * len(names), 4))
for j, n in enumerate(names):
    p = pos[n]
    h, _, _ = np.histogram2d(p[:, 0], p[:, 1], bins=[bins, bins])
    q = h[h > 0] / h.sum()
    near = (np.abs(p[:, 0] - 112) < 12) | (p.min(1) < 12 + 10) | (p.max(1) > 224 - 12 - 10)
    nn = ref_tree.query(p[::5])[0]
    out[n] = {"samples": int(len(p)), "bins_visited": int((h > 0).sum()), "bins_total": int(h.size),
              "entropy_bits": round(float(-(q * np.log2(q)).sum()), 3),
              "frac_near_wall_or_border": round(float(near.mean()), 4),
              "mean_nn_dist_to_first_px": round(float(nn.mean()), 3)}
    ax = fig.add_subplot(1, len(names), j + 1)
    ax.imshow(np.log1p(h.T), origin="lower", extent=[0, 224, 0, 224], cmap="viridis")
    ax.set_title(f"{n}\nbins {out[n]['bins_visited']}, H={out[n]['entropy_bits']} bits", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("agent-position occupancy (log counts)")
fig.tight_layout()
fig.savefig(ROOT / "figures" / "coverage.png", dpi=120)
(ROOT / "results" / "coverage.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
