"""TDD tests for Burst-Diffusion v0.

Each test pins one architectural commitment from paper/03_ARCHITECTURE.md.
A failing test means the architectural claim is not enforced in code.
"""
from __future__ import annotations

import inspect
import torch

from src.burst import BurstDiffusion, BurstConfig, OrderInvarianceLoss


# ---------------------------------------------------------------------------
# Tiny config used for every test — must run fast on Mac CPU
# ---------------------------------------------------------------------------
TINY = BurstConfig(
    vocab_size=64,
    max_len=16,
    d_model=32,
    d_meaning=24,
    n_enc_layers=1,
    n_dec_layers=1,
    n_heads=2,
    pad_id=0,
    mask_id=1,
)


# ---------------------------------------------------------------------------
# Shape & API tests
# ---------------------------------------------------------------------------
def test_encoder_full_returns_meaning_latent():
    model = BurstDiffusion(TINY)
    x = torch.randint(2, TINY.vocab_size, (4, TINY.max_len))
    c = torch.randint(2, TINY.vocab_size, (4, 4))
    mu, logvar = model.encode_full(x, c)
    assert mu.shape == (4, TINY.d_meaning)
    assert logvar.shape == (4, TINY.d_meaning)


def test_prior_returns_distribution_over_M():
    model = BurstDiffusion(TINY)
    c = torch.randint(2, TINY.vocab_size, (4, 4))
    mu_p, logvar_p = model.prior(c)
    assert mu_p.shape == (4, TINY.d_meaning)
    assert logvar_p.shape == (4, TINY.d_meaning)


def test_decoder_strict_bottleneck_signature():
    """Decoder must accept (M, mask) ONLY — never x or revealed token IDs.

    This pins the central architectural commitment of Burst-Diffusion.
    A reviewer would scrutinize this; the test enforces it.
    """
    model = BurstDiffusion(TINY)
    sig = inspect.signature(model.decode)
    params = set(sig.parameters.keys())
    forbidden = {"x", "x_partial", "tokens", "x_revealed", "input_ids"}
    assert not (params & forbidden), (
        f"Decoder leaked token-content params: {params & forbidden}. "
        "Burst-Diffusion's bottleneck demands the decoder see only (M, mask)."
    )
    assert "M" in params and "mask" in params


def test_decoder_logits_shape():
    model = BurstDiffusion(TINY)
    M = torch.randn(4, TINY.d_meaning)
    mask = torch.zeros(4, TINY.max_len, dtype=torch.bool)
    logits = model.decode(M, mask)
    assert logits.shape == (4, TINY.max_len, TINY.vocab_size)


# ---------------------------------------------------------------------------
# Order-invariance loss properties
# ---------------------------------------------------------------------------
def test_oi_loss_zero_on_identical_inputs():
    loss_fn = OrderInvarianceLoss()
    M = torch.randn(8, 24)
    val = loss_fn(M, M)
    assert val.item() < 1e-7, f"OI loss should be 0 on identical inputs, got {val.item()}"


def test_oi_loss_positive_on_different_inputs():
    loss_fn = OrderInvarianceLoss()
    torch.manual_seed(0)
    M1 = torch.randn(8, 24)
    M2 = torch.randn(8, 24)
    val = loss_fn(M1, M2)
    assert val.item() > 0.1, f"OI loss should be substantially positive on random inputs, got {val.item()}"


def test_oi_loss_dimension_normalized():
    """OI loss should be ~scale-invariant in d_M so λ_OI is comparable across configs."""
    torch.manual_seed(0)
    loss_fn = OrderInvarianceLoss()
    a16 = torch.randn(32, 16)
    b16 = torch.randn(32, 16)
    a512 = torch.randn(32, 512)
    b512 = torch.randn(32, 512)
    v16 = loss_fn(a16, b16).item()
    v512 = loss_fn(a512, b512).item()
    # both should be order-of-magnitude ~2 (variance of N(0,1) - N(0,1) is 2 per dim, normalized)
    assert 0.5 < v16 < 5.0
    assert 0.5 < v512 < 5.0


# ---------------------------------------------------------------------------
# End-to-end forward + loss
# ---------------------------------------------------------------------------
def test_forward_pass_returns_finite_loss():
    torch.manual_seed(0)
    model = BurstDiffusion(TINY)
    B, L = 2, TINY.max_len
    x = torch.randint(2, TINY.vocab_size, (B, L))
    c = torch.randint(2, TINY.vocab_size, (B, 4))
    out = model.forward(x, c)
    assert "loss" in out and torch.isfinite(out["loss"])
    for k in ("loss_rec", "loss_kl", "loss_oi"):
        assert k in out and torch.isfinite(out[k])


def test_gradients_flow_through_meaning_latent():
    """If gradients don't reach M, the bottleneck is broken (M is being ignored)."""
    torch.manual_seed(0)
    model = BurstDiffusion(TINY)
    B, L = 2, TINY.max_len
    x = torch.randint(2, TINY.vocab_size, (B, L))
    c = torch.randint(2, TINY.vocab_size, (B, 4))
    out = model.forward(x, c)
    out["loss"].backward()
    # The encoder's mu projection must receive non-zero gradient.
    g = model.encoder.mu_head.weight.grad
    assert g is not None and g.abs().sum().item() > 0.0


def test_one_step_overfit_drops_loss():
    """Single batch, 30 steps: loss must visibly drop. Sanity that training learns at all."""
    torch.manual_seed(0)
    model = BurstDiffusion(TINY)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    B, L = 2, TINY.max_len
    x = torch.randint(2, TINY.vocab_size, (B, L))
    c = torch.randint(2, TINY.vocab_size, (B, 4))
    losses = []
    for _ in range(30):
        out = model.forward(x, c)
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
        losses.append(out["loss"].item())
    assert losses[-1] < losses[0] * 0.8, (
        f"Loss did not drop on overfit: {losses[0]:.3f} → {losses[-1]:.3f}"
    )


def test_invariance_loss_drops_when_oi_enabled():
    """Causal sanity: with λ_OI > 0 the partial-encoder produces M's that are
    measurably closer (squared dist / d_M) than with λ_OI = 0.

    Cosine similarity saturates at tiny scale (vocab=64, L=16); we use the
    actual optimized quantity for sensitivity. Threshold: ≥ 30% reduction.
    """
    torch.manual_seed(0)

    def train_and_measure(lam: float, steps: int = 100) -> float:
        cfg = BurstConfig(**{**TINY.__dict__, "lambda_oi": lam})
        model = BurstDiffusion(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        B, L = 8, TINY.max_len
        x = torch.randint(2, TINY.vocab_size, (B, L))
        c = torch.randint(2, TINY.vocab_size, (B, 4))
        for _ in range(steps):
            out = model.forward(x, c)
            opt.zero_grad()
            out["loss"].backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            # Aggressively different masks (disjoint halves)
            mask_a = torch.zeros(B, L, dtype=torch.bool)
            mask_b = torch.zeros(B, L, dtype=torch.bool)
            mask_a[:, : L // 2] = True
            mask_b[:, L // 2 :] = True
            M_a, _ = model.encode_partial(x, c, mask_a)
            M_b, _ = model.encode_partial(x, c, mask_b)
            d = ((M_a - M_b) ** 2).sum(dim=-1).mean().item() / M_a.size(-1)
        return d

    d_no_oi = train_and_measure(lam=0.0)
    d_with_oi = train_and_measure(lam=5.0)
    assert d_with_oi < d_no_oi * 0.7, (
        f"λ_OI failed to reduce invariance distance: "
        f"no_oi={d_no_oi:.4f}, with_oi={d_with_oi:.4f} (need with_oi < 0.7 * no_oi)"
    )
