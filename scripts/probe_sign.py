"""Linear probes: can the hidden per-episode drift sign be read out of LeWM's representations?

    python scripts/probe_sign.py --data tworoom_episode_noisy2n2 --models tworoom pft_none_s0 pft_epnoisy_s0

For k = 1, 2, 3 history frames (spaced one action block = 5 env steps apart, as the predictor sees them)
we fit a logistic-regression probe for the sign on held-out episodes (80/20 split by episode) from:

  encoder   the k frame embeddings and the k-1 action blocks between them, concatenated. If position
            is linearly encoded, "displacement minus commanded motion" is linear in these, so a linear
            probe can in principle find the drift.
  predictor the predictor's output (predicted next embedding) after seeing those k frames and actions,
            concatenated with the current frame's embedding, for each model in --models. If the predictor uses the drift, its prediction differs by sign.
  true_disp reference: the true y displacement minus the commanded y motion over the k-1 blocks,
            i.e. what the Bayesian filter sees. Its accuracy is the ceiling given the per-step noise.

Two window settings:
  from_start  windows begin at the episode's first frame (1500 windows, one per episode). No drift has
              accumulated, so with k = 1 nothing can know the sign (~50% is the sanity check).
  anytime     random windows. Here position alone is informative (a persistent push moves the agent
              up or down, and pins it against the border), so the position_only baseline is reported.
Also reported: each model's next-embedding MSE on held-out windows for k = 1, 2, 3 frames of history.
If a model uses history to infer the drift, its error falls with k more than the control's does.
High encoder accuracy but low predictor accuracy = the information is there but the predictor does not
carry it into its prediction (so the planner cannot use it).
Output: results/probe_sign.json and a markdown table on stdout.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.context_model import load_model  # noqa: E402
from scripts.predictor_finetune import FRAMESKIP, action_stats  # noqa: E402

SPEED = 5.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="tworoom_episode_noisy2n2")
    p.add_argument("--models", nargs="+", default=["tworoom"])
    p.add_argument("--n", type=int, default=20000, help="windows sampled per k")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "results" / "probe_sign.json"))
    a = p.parse_args()
    home = Path(os.environ["STABLEWM_HOME"])
    c = np.load(home / "emb_cache" / f"{a.data}__tworoom.npz")
    emb, ep, sign = c["emb"], c["ep_idx"], c["episode_sign"]
    assert np.abs(sign).min() == 1.0, "dataset has no episode_sign column"
    mu, sd = action_stats(home)
    act_n = ((np.nan_to_num(c["action"]) - mu) / sd).astype(np.float32)
    act_raw = np.clip(np.nan_to_num(c["action"]), -1, 1)
    pos = c["pos_agent"]
    rng = np.random.default_rng(a.seed)
    eps = np.unique(ep)
    test_eps = set(rng.choice(eps, len(eps) // 5, replace=False).tolist())
    models = {m: load_model(m).cuda().eval() for m in a.models}

    step = c["step_idx"]
    results, mse = {}, {}
    for setting in ("from_start", "anytime"):
        results[setting] = {}
        for k in (1, 2, 3):
            span = FRAMESKIP * k  # frames at r, r+5, .., r+5(k-1); block k-1 follows the last frame
            r = np.arange(len(ep) - span)
            r = r[ep[r] == ep[r + span]]  # the next frame (prediction target) is in the same episode
            if setting == "from_start":
                # Clean version: the window starts at the first frame of the episode, so no drift has
                # accumulated yet and one frame carries no information about the sign.
                r = r[step[r] == 0]
            else:
                r = rng.choice(r, min(a.n, len(r)), replace=False)
            fr = r[:, None] + np.arange(k) * FRAMESKIP
            ar = fr[:, :, None] + np.arange(FRAMESKIP)
            y = (sign[r] > 0).astype(int)
            test = np.array([e in test_eps for e in ep[r]])
            e_k = emb[fr]
            a_k = act_n[ar].reshape(len(r), k, -1)
            feats = {"encoder": np.concatenate([e_k.reshape(len(r), -1), a_k[:, :-1].reshape(len(r), -1)], 1)}
            dy = pos[fr[:, -1], 1] - pos[fr[:, 0], 1]
            cmd = act_raw[ar[:, :-1], 1].sum((1, 2)) * SPEED if k > 1 else np.zeros(len(r))
            feats["true_disp"] = (dy - cmd)[:, None]
            # Confound check: how much does the agent's position alone (last frame) say about the sign?
            feats["position_only"] = pos[fr[:, -1]]
            target = emb[r + span]
            with torch.no_grad():
                for name, m in models.items():
                    out = []
                    for s0 in range(0, len(r), 2048):
                        et = torch.from_numpy(e_k[s0:s0 + 2048]).cuda()
                        at = torch.from_numpy(a_k[s0:s0 + 2048]).cuda()
                        out.append(m.predict(et, m.action_encoder(at))[:, -1].cpu().numpy())
                    out = np.concatenate(out)
                    # The predicted next embedding only reveals the push *relative to where the agent is
                    # now*, so the probe also gets the current frame's embedding.
                    feats[f"predictor:{name}"] = np.concatenate([out, e_k[:, -1]], 1)
                    mse.setdefault(setting, {}).setdefault(name, {})[k] = round(
                        float(((out[test] - target[test]) ** 2).mean()), 5)
            results[setting][k] = {}
            for name, X in feats.items():
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1))
                clf.fit(X[~test], y[~test])
                results[setting][k][name] = round(float(clf.score(X[test], y[test])), 4)
            print(f"{setting} k={k} (n={len(r)}): " + "  ".join(f"{n}={v:.3f}" for n, v in results[setting][k].items()),
                  flush=True)
        print(f"{setting} next-embedding MSE on held-out windows, by k: {mse[setting]}", flush=True)

    Path(a.out).write_text(json.dumps({"data": a.data, "models": a.models, "accuracy": results,
                                       "pred_mse": mse}, indent=2))
    for setting, res in results.items():
        print(f"\n{setting}\n| feature | " + " | ".join(f"k={k}" for k in res) + " |")
        print("|---|" + "---|" * len(res))
        for n in res[1]:
            print(f"| {n} | " + " | ".join(f"{res[k][n]:.2f}" for k in res) + " |")


if __name__ == "__main__":
    main()
