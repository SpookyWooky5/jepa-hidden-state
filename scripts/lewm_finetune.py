"""Fine-tune the released LeWM TwoRoom checkpoint on a (drift) dataset. Run in the LeWM venv:

    export STABLEWM_HOME=~/.stable-wm
    python scripts/lewm_finetune.py --data tworoom_random_sign4 --steps 3000 --name ft_random_sign4

Why fine-tune instead of training from scratch: LeWM's recipe (100 epochs, batch 128, bf16) does not
fit a 4 GB GTX 1650. Starting from the released weights, a few thousand steps on drift data let the
predictor adapt to the new dynamics. Run the same recipe on no-drift replay data as a control, so
that the effect of fine-tuning itself is separated from the effect of drift.

The loss is LeWM's, unchanged (le-wm train.py, MIT): MSE between predicted and actual next
embeddings (no stop-gradient on the target) + 0.09 * SIGReg over the embeddings of every time step.
Data layout matches config/train/data/tworoom.yaml: 3 history frames + 1 target, frameskip 5
(each step's action is the 5 raw actions concatenated, 10 dims). Actions and proprio are normalised
with the statistics of the *original* tworoom dataset, as at evaluation time.

Differences from the original recipe (all because of the 4 GB GPU): effective batch 32 (16 x 2
accumulated) instead of 128,
fp16 autocast instead of bf16, constant learning rate 5e-5 after a short warm-up, and a fixed
number of steps instead of 100 epochs.

Output: $STABLEWM_HOME/checkpoints/<name>/weights.pt + config.json (loadable by lewm_eval.py
--checkpoint <name>) and a loss log in runs/finetune/<name>.csv.
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch

ROOT = Path(__file__).resolve().parent.parent
# Path to a clone of github.com/lucas-maes/le-wm (for SIGReg and its preprocessing); default: next to this repo.
LEWM_REPO = Path(os.environ.get("LEWM_REPO", ROOT.parent / "le-wm"))
sys.path.insert(0, str(LEWM_REPO))
from module import SIGReg  # noqa: E402  (LeWM's regulariser, from the official repo)
from utils import ZScoreNormalizer, get_img_preprocessor  # noqa: E402


def normalizer(stats_ds, col):
    data = torch.from_numpy(np.array(stats_ds.get_col_data(col)))
    data = data[~torch.isnan(data).any(dim=1)]
    z = ZScoreNormalizer(data.mean(0, keepdim=True), data.std(0, keepdim=True))
    return spt.data.transforms.WrapTorchTransform(z, source=col, target=col)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="dataset name under $STABLEWM_HOME/datasets (no .h5)")
    p.add_argument("--name", required=True, help="output checkpoint name")
    p.add_argument("--init", default="tworoom", help="checkpoint to start from")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=2, help="gradient accumulation; effective batch = batch * accum")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=3072)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    home = Path(swm.data.utils.get_cache_dir())

    dataset = swm.data.load_dataset(f"{a.data}.h5", num_steps=4, frameskip=5,
                                    keys_to_load=["pixels", "action", "proprio"],
                                    keys_to_cache=["action", "proprio"])
    stats = swm.data.HDF5Dataset("tworoom", keys_to_cache=["action", "proprio"], cache_dir=home)
    dataset.transform = spt.data.transforms.Compose(
        get_img_preprocessor(source="pixels", target="pixels", img_size=224),
        normalizer(stats, "action"), normalizer(stats, "proprio"))
    loader = torch.utils.data.DataLoader(dataset, batch_size=a.batch, shuffle=True, drop_last=True,
                                         num_workers=a.workers, persistent_workers=True, pin_memory=True,
                                         generator=torch.Generator().manual_seed(a.seed))

    model = swm.wm.utils.load_pretrained(a.init).cuda().train()
    sigreg = SIGReg(knots=17, num_proj=1024).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))
    scaler = torch.amp.GradScaler()

    log_dir = ROOT / "runs" / "finetune"
    log_dir.mkdir(parents=True, exist_ok=True)
    log = open(log_dir / f"{a.name}.csv", "w")
    log.write("step,loss,pred_loss,sigreg_loss,seconds\n")
    print(f"{len(dataset)} samples; fine-tuning {a.init} -> {a.name} for {a.steps} steps", flush=True)

    step, micro, t0 = 0, 0, time.time()
    opt.zero_grad(set_to_none=True)
    while step < a.steps:
        for batch in loader:
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items() if torch.is_tensor(v)}
            batch["action"] = torch.nan_to_num(batch["action"], 0.0)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model.encode(batch)
                emb, act_emb = out["emb"], out["act_emb"]  # (B, 4, D)
                pred = model.predict(emb[:, :3], act_emb[:, :3])  # predicts frames 1..3
                pred_loss = (pred.float() - emb[:, 1:].float()).pow(2).mean()
                sig_loss = sigreg(emb.float().transpose(0, 1))
                loss = pred_loss + 0.09 * sig_loss
            scaler.scale(loss / a.accum).backward()
            micro += 1
            if micro % a.accum:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            if step % 50 == 0 or step == 1:
                el = time.time() - t0
                log.write(f"{step},{loss.item():.5f},{pred_loss.item():.5f},{sig_loss.item():.5f},{el:.0f}\n")
                log.flush()
                if step % 250 == 0 or step == 1:
                    print(f"step {step:5d}  loss {loss.item():.4f}  pred {pred_loss.item():.4f}  "
                          f"sigreg {sig_loss.item():.4f}  ({el / 60:.1f} min)", flush=True)
            if step >= a.steps:
                break

    out_dir = home / "checkpoints" / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.eval().state_dict(), out_dir / "weights.pt")
    shutil.copy(home / "checkpoints" / a.init / "config.json", out_dir / "config.json")
    (out_dir / "finetune_args.json").write_text(json.dumps(vars(a), indent=2))
    print(f"saved {out_dir}", flush=True)


if __name__ == "__main__":
    main()
