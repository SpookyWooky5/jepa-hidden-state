"""LatentCEMPolicy._rollout must reproduce LeWM.rollout exactly (runs on CPU; needs the LeWM venv
and the released checkpoint under $STABLEWM_HOME)."""
import os

import pytest
import torch

swm = pytest.importorskip("stable_worldmodel")
if not os.environ.get("STABLEWM_HOME"):
    pytest.skip("STABLEWM_HOME not set", allow_module_level=True)

from planning.latent_policy import LatentCEMPolicy  # noqa: E402
from scripts.context_model import add_context, load_model  # noqa: E402


@pytest.fixture(scope="module")
def model():
    return load_model("tworoom").eval()


@pytest.mark.parametrize("hist", [1, 3])
def test_rollout_matches_lewm(model, hist):
    torch.manual_seed(0)
    B, S, H, A = 2, 4, 5, 10
    pol = LatentCEMPolicy(model, None, device="cpu")
    with torch.no_grad():
        pix = torch.randn(B, hist, 3, 224, 224)
        emb = model.encode({"pixels": pix})["emb"]                         # [B, hist, D]
        past = torch.randn(B, hist - 1, A)
        cand = torch.randn(B, S, H, A)
        ours = pol._rollout(emb.repeat_interleave(S, 0), past.repeat_interleave(S, 0),
                            cand.reshape(B * S, H, A)).view(B, S, -1)
        seq = torch.cat([past[:, None].expand(B, S, hist - 1, A), cand], dim=2)
        info = {"pixels": pix[:, None].expand(B, S, *pix.shape[1:]), "emb": emb[:, None].expand(B, S, -1, -1)}
        ref = model.rollout(info, seq)["predicted_emb"][:, :, -1]
    assert torch.allclose(ours, ref, atol=1e-4), (ours - ref).abs().max()


def test_zero_context_is_identity():
    m = load_model("tworoom").eval()
    a = torch.randn(3, 4, 10)
    with torch.no_grad():
        before = m.action_encoder(a)
        add_context(m)
        m.set_context(torch.tensor([1.0, -1.0, 1.0]))
        after = m.action_encoder(a)
    assert torch.allclose(before, after)
