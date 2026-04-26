"""Smoke tests that the baselines have the same training-loop API as Burst."""
from __future__ import annotations

import torch

from src.burst import BurstConfig
from src.baselines import ARTransformer, MDLMBaseline


TINY = BurstConfig(
    vocab_size=64, max_len=16, d_model=32, d_meaning=24,
    n_enc_layers=1, n_dec_layers=1, n_heads=2, pad_id=0, mask_id=1,
)


def test_ar_forward():
    m = ARTransformer(TINY)
    x = torch.randint(2, TINY.vocab_size, (4, TINY.max_len))
    out = m.forward(x, x[:, :0])
    assert torch.isfinite(out["loss"]) and out["loss"].dim() == 0


def test_mdlm_forward():
    m = MDLMBaseline(TINY)
    x = torch.randint(2, TINY.vocab_size, (4, TINY.max_len))
    out = m.forward(x, x[:, :0])
    assert torch.isfinite(out["loss"]) and out["loss"].dim() == 0


def test_ar_loss_drops_on_overfit():
    torch.manual_seed(0)
    m = ARTransformer(TINY)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    x = torch.randint(2, TINY.vocab_size, (4, TINY.max_len))
    losses = []
    for _ in range(30):
        out = m.forward(x, x[:, :0])
        opt.zero_grad(); out["loss"].backward(); opt.step()
        losses.append(out["loss"].item())
    assert losses[-1] < losses[0] * 0.7


def test_mdlm_loss_drops_on_overfit():
    """MDLM has high per-step variance (random mask rate) so we use
    a moving average and 80 steps."""
    torch.manual_seed(0)
    m = MDLMBaseline(TINY)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    x = torch.randint(2, TINY.vocab_size, (4, TINY.max_len))
    losses = []
    for _ in range(80):
        out = m.forward(x, x[:, :0])
        opt.zero_grad(); out["loss"].backward(); opt.step()
        losses.append(out["loss"].item())
    early = sum(losses[:10]) / 10
    late = sum(losses[-10:]) / 10
    assert late < early * 0.8, f"MDLM loss did not drop enough: {early:.3f} → {late:.3f}"
