"""Fine-tune only LeWM's predictor and action encoder, on cached (frozen-encoder) embeddings.

    python scripts/predictor_finetune.py --data tworoom_episode_noisy2n2 --name pft_epnoisy_s0 --seed 0
    python scripts/predictor_finetune.py ... --context sign      # variant (c): drift sign as an input

Training windows are the same as LeWM training (and scripts/lewm_finetune.py): 4 frames spaced
FRAMESKIP=5 rows apart within one episode; the action for each frame is the 5 raw actions that follow
it, concatenated (10 numbers), z-scored with the original TwoRoom action statistics. Loss: predict
frames 1..3 from frames 0..2 (+ their actions) with the 3-frame causal predictor, MSE to the cached
embeddings. SIGReg is dropped: it regularises the encoder's embeddings, which are frozen here.

Why freeze the encoder (see docs/details.md §3): one frame cannot show the drift, so any drift
inference from history has to happen in the predictor; freezing the encoder isolates exactly that, and
makes each run take minutes, so 3 seeds per variant are affordable.

Saves $STABLEWM_HOME/checkpoints/<name>/{weights.pt, config.json} loadable by load_pretrained (for
--context sign also context.sign with the learned sign vector), and runs/finetune/<name>.csv.
"""

import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.context_model import add_context, ckpt_dir, load_model  # noqa: E402

FRAMESKIP, NUM_FRAMES = 5, 4


def action_stats(home):
    """Mean/std of the 2-d actions of the original dataset (what the released model was trained with)."""
    import h5py
    a = h5py.File(home / "datasets" / "tworoom.h5", "r")["action"][:]
    a = a[~np.isnan(a).any(1)]
    return a.mean(0), a.std(0)


def windows(ep_idx):
    """Start rows r such that rows r .. r + FRAMESKIP*NUM_FRAMES - 1 lie in one episode."""
    span = FRAMESKIP * NUM_FRAMES
    r = np.arange(len(ep_idx) - span + 1)
    return r[ep_idx[r] == ep_idx[r + span - 1]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--init", default="tworoom")
    p.add_argument("--context", default="none", choices=["none", "sign"])
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    home = Path(os.environ["STABLEWM_HOME"])
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    c = np.load(home / "emb_cache" / f"{a.data}__{a.init}.npz")
    emb = torch.from_numpy(c["emb"]).cuda()
    mu, sd = action_stats(home)
    act = torch.from_numpy(((np.nan_to_num(c["action"]) - mu) / sd).astype(np.float32)).cuda()
    sign = torch.from_numpy(c["episode_sign"].astype(np.float32)).cuda()
    starts = windows(c["ep_idx"])
    print(f"{len(starts)} windows; fine-tuning predictor of {a.init} -> {a.name} "
          f"(context={a.context}) for {a.steps} steps", flush=True)

    model = load_model(a.init).cuda()
    if a.context == "sign":
        add_context(model)
    model.encoder.requires_grad_(False)
    model.projector.requires_grad_(False)
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))
    model.train()

    frame_off = torch.arange(NUM_FRAMES, device="cuda") * FRAMESKIP              # [4]
    act_off = frame_off[:, None] + torch.arange(FRAMESKIP, device="cuda")        # [4, 5]
    log_path = ROOT / "runs" / "finetune" / f"{a.name}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["step", "pred_loss", "seconds"])
        for step in range(1, a.steps + 1):
            r = torch.from_numpy(rng.choice(starts, a.batch)).cuda()
            e = emb[r[:, None] + frame_off]                                       # [B, 4, D]
            ac = act[r[:, None, None] + act_off].flatten(2)                       # [B, 4, 10]
            if a.context == "sign":
                model.set_context(sign[r])
            ae = model.action_encoder(ac)
            pred = model.predict(e[:, :3], ae[:, :3])
            loss = F.mse_loss(pred, e[:, 1:])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if step == 1 or step % 250 == 0:
                w.writerow([step, f"{loss.item():.5f}", int(time.time() - t0)])
                fh.flush()
                print(f"step {step:5d}  pred {loss.item():.4f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)

    out = ckpt_dir(a.name)
    out.mkdir(parents=True, exist_ok=True)
    sd_ = model.state_dict()
    if a.context == "sign":  # store the plain LeWM weights (load_pretrained-compatible) + the sign vector
        torch.save({"w": model.action_encoder.w.detach().cpu()}, out / "context.sign")
        sd_ = {k.replace("action_encoder.base.", "action_encoder."): v for k, v in sd_.items()
               if k != "action_encoder.w"}
    src = ckpt_dir(a.init)
    torch.save(sd_, out / "weights.pt")
    shutil.copy(src / "config.json", out / "config.json")
    (out / "finetune_args.json").write_text(json.dumps(vars(a), indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
