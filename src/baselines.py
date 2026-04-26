"""Parameter-matched baselines for the Burst-Diffusion paper.

  - ARTransformer: causal decoder-only LM (the standard).
  - MDLM: masked discrete diffusion LM (decoder sees x⊙mask, no global latent).

These are deliberately implemented in the same code style as src/burst.py
so the ablation table is honest — same blocks, same optimizer, same data.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.burst import TransformerBlock, Embeddings, BurstConfig


# ---------------------------------------------------------------------------
# Plain causal AR baseline
# ---------------------------------------------------------------------------
class ARTransformer(nn.Module):
    """Decoder-only causal Transformer LM. Trained with shifted-target CE."""
    def __init__(self, cfg: BurstConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = Embeddings(cfg.vocab_size, cfg.d_model, cfg.max_len + 32, cfg.pad_id)
        self.blocks = nn.ModuleList(
            TransformerBlock(cfg.d_model, cfg.n_heads, cfg.ff_mult, cfg.dropout, causal=True)
            for _ in range(cfg.n_dec_layers)
        )
        self.ln = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size)

    def forward(self, x: torch.Tensor, c: torch.Tensor | None = None) -> dict:
        # Use [c | x] as the input; predict shifted x.
        if c is not None and c.numel() > 0:
            seq = torch.cat([c, x], dim=1)
        else:
            seq = x
        h = self.embed(seq)
        for blk in self.blocks:
            h = blk(h)
        h = self.ln(h)
        logits = self.head(h)
        # Loss only on x positions, shifted by 1 (predict next token).
        if c is not None and c.numel() > 0:
            offset = c.size(1)
            logits_x = logits[:, offset - 1 : offset + x.size(1) - 1]  # predict x[:,0..L-1]
        else:
            logits_x = logits[:, :-1]
            x = x[:, 1:]
        loss = F.cross_entropy(
            logits_x.reshape(-1, logits_x.size(-1)),
            x.reshape(-1),
            ignore_index=self.cfg.pad_id,
        )
        return {"loss": loss, "loss_rec": loss.detach(),
                "loss_kl": torch.tensor(0.0), "loss_oi": torch.tensor(0.0)}


# ---------------------------------------------------------------------------
# MDLM-style baseline (no global latent, no OI loss, decoder sees x⊙mask)
# ---------------------------------------------------------------------------
class MDLMBaseline(nn.Module):
    """Simple MDLM-style baseline. Uniform mask rate sampled per batch.
    Decoder is the same Transformer used in Burst — but it directly ingests
    token IDs at unmasked positions (no bottleneck). This is the "no bottleneck,
    no latent, no OI" corner of the ablation cube.
    """
    def __init__(self, cfg: BurstConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = Embeddings(cfg.vocab_size, cfg.d_model, cfg.max_len + 32, cfg.pad_id)
        self.blocks = nn.ModuleList(
            TransformerBlock(cfg.d_model, cfg.n_heads, cfg.ff_mult, cfg.dropout)
            for _ in range(cfg.n_dec_layers)
        )
        self.ln = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size)

    def forward(self, x: torch.Tensor, c: torch.Tensor | None = None) -> dict:
        B, L = x.shape
        # Uniform random mask rate per sample in [0.1, 0.9]
        rate = torch.rand(B, 1, device=x.device) * 0.8 + 0.1
        mask = (torch.rand(B, L, device=x.device) > rate)  # True = revealed
        x_in = torch.where(mask, x, torch.full_like(x, self.cfg.mask_id))
        if c is not None and c.numel() > 0:
            seq = torch.cat([c, x_in], dim=1)
        else:
            seq = x_in
        h = self.embed(seq)
        for blk in self.blocks:
            h = blk(h)
        h = self.ln(h)
        if c is not None and c.numel() > 0:
            logits = self.head(h[:, c.size(1) :])
        else:
            logits = self.head(h)
        # Predict at masked positions
        predict_mask = ~mask
        loss = F.cross_entropy(
            logits[predict_mask],
            x[predict_mask],
            ignore_index=self.cfg.pad_id,
        )
        return {"loss": loss, "loss_rec": loss.detach(),
                "loss_kl": torch.tensor(0.0), "loss_oi": torch.tensor(0.0)}
