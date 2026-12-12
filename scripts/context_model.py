"""Loading LeWM checkpoints, including the "drift sign given as input" variant.

The upper-bound model in the history experiment (variant c) gets the episode's drift sign as an extra
input. We add it in the smallest way that changes nothing else: the action embedding gets
`sign * w` added, where w is one learned vector (initialised to zero, so the model starts out exactly
equal to the one it was fine-tuned from). The action embedding already conditions every predictor
step, so this gives the predictor the sign at every step.

Checkpoint layout: $STABLEWM_HOME/checkpoints/<name>/{weights.pt, config.json} as written by
load_pretrained-compatible scripts, plus context.sign = {"w": tensor[E]} for the context variant.
"""

import os
from pathlib import Path

import stable_worldmodel as swm
import torch
from torch import nn


class ContextActionEncoder(nn.Module):
    def __init__(self, base: nn.Module, emb_dim: int):
        super().__init__()
        self.base = base
        self.w = nn.Parameter(torch.zeros(emb_dim))
        self.ctx = None  # [N] set before each forward via set_context

    def forward(self, a):
        e = self.base(a)
        if self.ctx is None:
            return e
        assert self.ctx.shape[0] == e.shape[0], (self.ctx.shape, e.shape)
        return e + self.ctx.to(e.dtype)[:, None, None] * self.w


def add_context(model, emb_dim=None):
    dev = next(model.parameters()).device
    if emb_dim is None:
        with torch.no_grad():
            emb_dim = model.action_encoder(torch.zeros(1, 1, 10, device=dev)).shape[-1]
    model.action_encoder = ContextActionEncoder(model.action_encoder, emb_dim).to(dev)

    def set_context(ctx):
        model.action_encoder.ctx = ctx
    model.set_context = set_context
    return model


def ckpt_dir(name):
    return Path(os.environ.get("STABLEWM_HOME", "~/.stable-wm")).expanduser() / "checkpoints" / name


def load_model(name):
    model = swm.wm.utils.load_pretrained(name)
    ctx_file = ckpt_dir(name) / "context.sign"
    if ctx_file.exists():
        w = torch.load(ctx_file, map_location="cpu")["w"]
        add_context(model, emb_dim=w.shape[0])
        model.action_encoder.w.data.copy_(w)
    return model
