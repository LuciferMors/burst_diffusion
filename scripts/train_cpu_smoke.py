"""CPU smoke train — proves end-to-end learning on a synthetic toy task.

Toy task: copy-with-permutation. Each sample is a length-16 sequence over a
small vocab where the LATER half is a permutation of the EARLIER half. A model
that learns a holistic meaning latent should easily encode "the multiset of
tokens" and reconstruct from it; a pure AR model would have to learn the
permutation distribution.

Goal: confirm in <60 seconds on Mac CPU that:
  - L_rec drops monotonically
  - L_oi drops monotonically (after warm-up)
  - Held-out reconstruction accuracy on masked positions exceeds chance (1/V)
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.burst import BurstDiffusion, BurstConfig  # noqa: E402


def make_toy_batch(B: int, L: int, V: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Each sequence: first L/2 random tokens; second L/2 = a permutation of the first."""
    half = L // 2
    first = torch.randint(2, V, (B, half), device=device)
    perm = torch.stack([torch.randperm(half, device=device) for _ in range(B)])
    second = torch.gather(first, 1, perm)
    x = torch.cat([first, second], dim=1)
    c = torch.full((B, 2), 2, device=device, dtype=torch.long)  # trivial prompt
    return x, c


def evaluate(model, B=32, L=16, V=64, device="cpu") -> dict:
    model.eval()
    with torch.no_grad():
        x, c = make_toy_batch(B, L, V, device)
        # Mask the entire second half — model must reconstruct from first half + M
        mask = torch.zeros(B, L, dtype=torch.bool, device=device)
        mask[:, : L // 2] = True
        # Use full encoder for this evaluation (oracle M)
        mu, logvar = model.encode_full(x, c)
        M = mu  # use mean for eval
        logits = model.decode(M, mask)
        pred = logits.argmax(dim=-1)
        correct = (pred[:, L // 2 :] == x[:, L // 2 :]).float().mean().item()
        # Order-invariance: encode partial under two disjoint masks
        m_a = torch.zeros(B, L, dtype=torch.bool, device=device); m_a[:, : L // 2] = True
        m_b = torch.zeros(B, L, dtype=torch.bool, device=device); m_b[:, L // 2 :] = True
        M_a, _ = model.encode_partial(x, c, m_a)
        M_b, _ = model.encode_partial(x, c, m_b)
        cos = torch.nn.functional.cosine_similarity(M_a, M_b, dim=-1).mean().item()
        d_norm = ((M_a - M_b) ** 2).sum(-1).mean().item() / M_a.size(-1)
    return {"recon_acc": correct, "M_cosine": cos, "M_dist_per_dim": d_norm}


def main():
    torch.manual_seed(0)
    cfg = BurstConfig(
        vocab_size=64,
        max_len=16,
        d_model=64,
        d_meaning=32,
        n_enc_layers=2,
        n_dec_layers=2,
        n_heads=4,
        beta_kl=0.01,
        lambda_oi=2.0,
        free_bits=0.0,  # don't apply free-bits at this tiny scale; KL is tiny
    )
    model = BurstDiffusion(cfg)
    n = sum(p.numel() for p in model.parameters())
    print(f"[cpu-smoke] params={n:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    B, L, V = 32, cfg.max_len, cfg.vocab_size
    steps = 400
    log_every = 50

    t0 = time.time()
    for step in range(steps + 1):
        x, c = make_toy_batch(B, L, V, "cpu")
        out = model.forward(x, c)
        opt.zero_grad()
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % log_every == 0:
            with torch.no_grad():
                ev = evaluate(model, B=64, L=L, V=V)
            print(
                f"step={step:4d}  "
                f"loss={out['loss'].item():.3f}  "
                f"rec={out['loss_rec'].item():.3f}  "
                f"kl={out['loss_kl'].item():.3f}  "
                f"oi={out['loss_oi'].item():.4f}  "
                f"|  recon_acc(2nd half)={ev['recon_acc']:.3f}  "
                f"M_cos={ev['M_cosine']:.3f}  "
                f"M_dist/dim={ev['M_dist_per_dim']:.4f}"
            )

    dt = time.time() - t0
    print(f"[cpu-smoke] done in {dt:.1f}s ({steps/dt:.1f} steps/sec)")

    final = evaluate(model, B=128, L=L, V=V)
    print(f"[cpu-smoke] final  recon_acc={final['recon_acc']:.3f}  M_cos={final['M_cosine']:.3f}  M_dist/dim={final['M_dist_per_dim']:.4f}")
    print(f"[cpu-smoke] chance baseline = {1/V:.4f}")

    # Pass criterion: recon_acc must beat 5x chance
    if final["recon_acc"] > 5.0 / V:
        print("[cpu-smoke] PASS — model learned holistic encoding")
        return 0
    print("[cpu-smoke] FAIL — model did not learn the toy task")
    return 1


if __name__ == "__main__":
    sys.exit(main())
