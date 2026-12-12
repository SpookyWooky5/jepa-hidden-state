"""CEM/MPC in a LeWM latent space, batched over environments, with optional frame history.

This replaces stable-worldmodel's WorldModelPolicy + CEMSolver for our experiments. The algorithm is
the same as theirs; what changes is what the planner is allowed to see and how often it replans:

* CEM: per environment, a Gaussian over (horizon, action_block * 2) normalised actions, initial std
  `var_scale`; each iteration samples `num_samples` candidates (the first one is the current mean),
  scores them, refits mean and std on the `topk` best; `n_steps` iterations; no clipping in
  normalised space. Cost = squared distance between the predicted embedding after the last block
  and the goal embedding. Warm start: when only part of a plan is executed, the unexecuted blocks
  initialise the next plan's mean (as WorldModelPolicy does), padded with zeros.
* Batching: all environments that need a plan at the same step are solved together on the GPU
  (in chunks), instead of one after another. Each environment still has its own independent CEM.
* History (`history`): LeWM's predictor is trained on 3 frames spaced one action block (5 env steps)
  apart, but stable-worldmodel's World only ever gives the policy the current frame
  (PlanConfig.history_len is not used by World), so the official TwoRoom eval plans from 1 frame.
  With history=3 we keep the frames seen at the last block boundaries and the action blocks that
  were *actually executed* (after clipping), and feed them to the predictor exactly as in training.
  Early in an episode fewer frames exist; then the planner uses what is there.
* Replanning (`receding`, env steps): 25 = execute the whole 5-block plan (LeWM's TwoRoom eval);
  5 = replan after every block.
* Context (`context_fn`): for the "drift sign given as input" upper-bound model, a function
  env -> float is called at planning time and passed to the model via model.set_context.
"""

import numpy as np
import torch

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class LatentCEMPolicy:
    HS = 3  # predictor context length used in LeWM training (and in LeWM.rollout)

    def __init__(self, model, action_scaler, horizon=5, action_block=5, receding=25, history=1,
                 num_samples=300, n_steps=30, topk=30, var_scale=1.0, seed=42, chunk=50,
                 context_fn=None, device="cuda", cost="final"):
        assert receding % action_block == 0 and receding <= horizon * action_block
        self.model, self.scaler = model, action_scaler
        self.h, self.b, self.receding, self.history = horizon, action_block, receding, history
        self.S, self.n_steps, self.topk, self.var_scale = num_samples, n_steps, topk, var_scale
        self.chunk, self.context_fn, self.device = chunk, context_fn, device
        # "final" = LeWM's cost (embedding distance to the goal after the last block); "all" = summed
        # over all blocks, needed when replanning every block (see OraclePolicy for why).
        assert cost in ("final", "all")
        self.cost = cost
        self.gen = torch.Generator(device).manual_seed(seed)
        self.type = "latent_cem"
        self.env = None
        self.plan_seconds = 0.0  # time spent inside CEM (reported by the eval script)

    # --- World interface -------------------------------------------------------------------
    def set_env(self, env):
        self.env = env
        n = env.num_envs
        self.queue = [[] for _ in range(n)]        # raw env actions still to execute
        self.t = [0] * n                           # env steps taken this episode
        self.frames = [[] for _ in range(n)]       # embeddings at past block boundaries
        self.blocks = [[] for _ in range(n)]       # normalised executed blocks, [b*2] each
        self.cur_block = [[] for _ in range(n)]    # raw actions executed in the current block
        self.next_init = [None] * n                # warm-start mean for the next plan
        self.goal_emb = [None] * n

    def set_seed(self, seed):
        self.gen.manual_seed(int(seed))

    @torch.no_grad()
    def get_action(self, info_dict, **kwargs):
        n = self.env.num_envs
        if info_dict.get("_needs_flush") is not None:
            for i, f in enumerate(info_dict["_needs_flush"]):
                if f:
                    self._reset_env(i)
        term = info_dict.get("terminated")
        dead = np.asarray(term, dtype=bool) if term is not None else np.zeros(n, bool)

        at_boundary = [i for i in range(n) if not dead[i] and self.t[i] % self.b == 0]
        if at_boundary:
            emb = self._encode(info_dict["pixels"][at_boundary])
            goals = [i for i in at_boundary if self.goal_emb[i] is None]
            if goals:
                gemb = self._encode(info_dict["goal"][goals])
                for j, i in enumerate(goals):
                    self.goal_emb[i] = gemb[j]
            for j, i in enumerate(at_boundary):
                if self.t[i] > 0:  # close the block that just finished
                    raw = np.clip(np.asarray(self.cur_block[i], np.float32), -1, 1)
                    self.blocks[i].append(torch.as_tensor(
                        self.scaler.transform(raw).reshape(-1), dtype=torch.float32, device=self.device))
                    self.cur_block[i] = []
                self.frames[i].append(emb[j])
                self.frames[i] = self.frames[i][-self.history:]
                self.blocks[i] = self.blocks[i][-(self.history - 1):] if self.history > 1 else []

        need = [i for i in range(n) if not dead[i] and not self.queue[i]]
        # group by available history length so each chunk is one tensor shape
        by_len = {}
        for i in need:
            by_len.setdefault(len(self.frames[i]), []).append(i)
        for _, idx in sorted(by_len.items()):
            for c in range(0, len(idx), self.chunk):
                self._plan(idx[c:c + self.chunk])

        out = np.full((n, 2), np.nan, dtype=np.float32)
        for i in range(n):
            if dead[i]:
                continue
            a = self.queue[i].pop(0)
            out[i] = a
            self.cur_block[i].append(a)
            self.t[i] += 1
        return out.reshape(*self.env.action_space.shape)

    # --- internals ---------------------------------------------------------------------------
    def _reset_env(self, i):
        self.queue[i], self.t[i], self.frames[i], self.blocks[i] = [], 0, [], []
        self.cur_block[i], self.next_init[i], self.goal_emb[i] = [], None, None

    def _encode(self, pix):
        """pix: numpy [B, 1, H, W, 3] uint8 (World's stacked info) -> embeddings [B, D]."""
        x = torch.as_tensor(np.asarray(pix)[:, -1], device=self.device).permute(0, 3, 1, 2).float() / 255.0
        x = (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)
        if x.shape[-1] != 224:
            x = torch.nn.functional.interpolate(x, size=224, mode="bilinear", antialias=True)
        return self.model.encode({"pixels": x[:, None]})["emb"][:, 0]

    def _plan(self, idx):
        import time
        t0 = time.time()
        self._plan_inner(idx)
        torch.cuda.synchronize() if self.device == "cuda" else None
        self.plan_seconds += time.time() - t0

    def _plan_inner(self, idx):
        B, S, H, A = len(idx), self.S, self.h, self.b * 2
        dev = self.device
        hist = torch.stack([torch.stack(self.frames[i]) for i in idx])          # [B, Hh, D]
        Hh = hist.shape[1]
        past = (torch.stack([torch.stack(self.blocks[i][-(Hh - 1):]) for i in idx])
                if Hh > 1 else torch.zeros(B, 0, A, device=dev))                 # [B, Hh-1, A]
        goal = torch.stack([self.goal_emb[i] for i in idx])                      # [B, D]
        if self.context_fn is not None:
            ctx = torch.tensor([self.context_fn(self.env.envs[i].unwrapped) for i in idx],
                               dtype=torch.float32, device=dev)
            self.model.set_context(ctx.repeat_interleave(S))

        mean = torch.zeros(B, H, A, device=dev)
        for j, i in enumerate(idx):
            if self.next_init[i] is not None:
                k = self.next_init[i].shape[0]
                mean[j, :k] = self.next_init[i]
        std = self.var_scale * torch.ones(B, H, A, device=dev)

        emb0 = hist.repeat_interleave(S, dim=0)                                  # [B*S, Hh, D]
        past0 = past.repeat_interleave(S, dim=0)
        goal0 = goal.repeat_interleave(S, dim=0)
        for _ in range(self.n_steps):
            cand = torch.randn(B, S, H, A, generator=self.gen, device=dev) * std[:, None] + mean[:, None]
            cand[:, 0] = mean
            pred = self._rollout(emb0, past0, cand.reshape(B * S, H, A), all_steps=self.cost == "all")
            d = ((pred - (goal0[:, None] if pred.ndim == 3 else goal0)) ** 2).sum(-1)
            cost = (d.sum(-1) if pred.ndim == 3 else d).view(B, S)
            top = cost.topk(self.topk, dim=1, largest=False).indices
            elite = cand[torch.arange(B, device=dev)[:, None], top]
            mean, std = elite.mean(1), elite.std(1)

        nb = self.receding // self.b
        for j, i in enumerate(idx):
            plan = mean[j, :nb].reshape(nb * self.b, 2).cpu().numpy()
            self.queue[i] = list(self.scaler.inverse_transform(plan).astype(np.float32))
            rest = mean[j, nb:]
            self.next_init[i] = rest if rest.shape[0] > 0 else None

    def _rollout(self, emb, past, cand, all_steps=False):
        """Same computation as LeWM.rollout: emb [N, Hh, D] history embeddings, past [N, Hh-1, A]
        executed blocks, cand [N, H, A] planned blocks -> predicted embedding after the last block."""
        m = self.model
        Hh, H = emb.shape[1], cand.shape[1]
        act = m.action_encoder(torch.cat([past, cand], dim=1))                   # [N, Hh-1+H, E]
        embs = list(emb.unbind(1))
        for t in range(H):
            lo = max(0, Hh + t - self.HS)  # sliding window of the last HS (=3, as trained) embeddings
            e = torch.stack(embs[lo:], dim=1)
            a = act[:, lo: Hh + t]
            embs.append(m.predict(e, a)[:, -1])
        return torch.stack(embs[Hh:], 1) if all_steps else embs[-1]
