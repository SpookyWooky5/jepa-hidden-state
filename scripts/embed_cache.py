"""Encode every frame of a TwoRoom dataset once with a frozen LeWM encoder and save the embeddings.

    python scripts/embed_cache.py --data tworoom_none0 [--model tworoom]

Why: for the history experiments we fine-tune only the predictor (and action encoder). A single frame
cannot show the drift, so inferring it from history is the predictor's job, and the encoder can stay
frozen. Then every frame's embedding is fixed and can be computed once; predictor fine-tuning and the
linear probes then run in minutes instead of ~40 min per run.

Output: $STABLEWM_HOME/emb_cache/<data>__<model>.npz with emb [N, D] (float32) and the per-row columns
action, ep_idx, step_idx, pos_agent, drift, and episode_sign (zeros if the dataset has none).
Preprocessing matches training: uint8 -> [0,1] -> ImageNet normalisation (frames are already 224 px).
"""

import argparse
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from planning.latent_policy import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from scripts.context_model import load_model  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", default="tworoom")
    p.add_argument("--batch", type=int, default=256)
    a = p.parse_args()
    home = Path(os.environ["STABLEWM_HOME"])
    out = home / "emb_cache" / f"{a.data}__{a.model}.npz"
    out.parent.mkdir(exist_ok=True)
    f = h5py.File(home / "datasets" / f"{a.data}.h5", "r")
    n = f["pixels"].shape[0]
    model = load_model(a.model).cuda().eval()
    mean, std = IMAGENET_MEAN.cuda(), IMAGENET_STD.cuda()
    embs, t0 = [], time.time()
    with torch.no_grad():  # fp32, same numerics as at planning time
        for s in range(0, n, a.batch):
            x = torch.from_numpy(f["pixels"][s:s + a.batch]).cuda().permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            embs.append(model.encode({"pixels": x[:, None]})["emb"][:, 0].float().cpu())
            if (s // a.batch) % 50 == 0:
                print(f"{s}/{n}  ({time.time() - t0:.0f}s)", flush=True)
    cols = {k: f[k][:] for k in ("action", "ep_idx", "step_idx", "pos_agent", "drift")}
    cols["episode_sign"] = f["episode_sign"][:] if "episode_sign" in f else np.zeros(n, np.float32)
    np.savez(out, emb=torch.cat(embs).numpy(), **cols)
    print(f"wrote {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
