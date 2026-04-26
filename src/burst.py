"""Burst-Diffusion v0 — minimal CPU-trainable reference implementation.

Architectural commitments (paper/03_ARCHITECTURE.md):
  1. Single fixed-dim global meaning latent M.
  2. Strict information bottleneck: decoder sees only (M, mask) — never token IDs.
  3. Order-invariance loss on the *partial* encoder: M(x⊙m1) ≈ M(x⊙m2) for two masks.

All names are English. No Sanskrit terms appear in code; see paper appendix for the glossary.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class BurstConfig:
    vocab_size: int = 8000
    max_len: int = 256
    d_model: int = 384
    d_meaning: int = 256        # dimensionality of M
    n_enc_layers: int = 6
    n_dec_layers: int = 8
    n_heads: int = 6
    ff_mult: int = 4
    dropout: float = 0.0
    pad_id: int = 0
    mask_id: int = 1
    # loss weights
    beta_kl: float = 0.1
    lambda_oi: float = 1.0
    free_bits: float = 0.5      # bits per dim minimum, prevents collapse

    def __post_init__(self):
        assert self.d_model % self.n_heads == 0


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_mult: int, dropout: float, causal: bool = False):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_mult * d_model),
            nn.GELU(),
            nn.Linear(ff_mult * d_model, d_model),
        )
        self.causal = causal

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Self-attention (bidirectional unless causal)
        attn_mask = None
        if self.causal:
            L = x.size(1)
            attn_mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), diagonal=1)
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=attn_mask, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + a
        x = x + self.ff(self.ln2(x))
        return x


class Embeddings(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, max_len: int, pad_id: int):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = nn.Embedding(max_len, d_model)
        self.scale = math.sqrt(d_model)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        L = ids.size(1)
        pos = torch.arange(L, device=ids.device)
        return self.tok(ids) * self.scale + self.pos(pos)


# ---------------------------------------------------------------------------
# Encoders, prior, decoder
# ---------------------------------------------------------------------------
class MeaningEncoder(nn.Module):
    """Bidirectional Transformer that pools to (mu, logvar) over M.

    Used twice per training step:
      (a) full mode: input = full target x  → M_full
      (b) partial mode: input = x ⊙ mask, masked positions replaced by [MASK]
          → M_partial; OI loss is applied here.
    """
    def __init__(self, cfg: BurstConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = Embeddings(cfg.vocab_size, cfg.d_model, cfg.max_len + 32, cfg.pad_id)
        self.blocks = nn.ModuleList(
            TransformerBlock(cfg.d_model, cfg.n_heads, cfg.ff_mult, cfg.dropout)
            for _ in range(cfg.n_enc_layers)
        )
        self.ln = nn.LayerNorm(cfg.d_model)
        # CLS-style summary token (learned)
        self.summary = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.mu_head = nn.Linear(cfg.d_model, cfg.d_meaning)
        self.logvar_head = nn.Linear(cfg.d_model, cfg.d_meaning)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = x.size(0)
        h_x = self.embed(x)
        h_c = self.embed(c)
        summary = self.summary.expand(B, -1, -1)
        h = torch.cat([summary, h_c, h_x], dim=1)
        # Treat pad ids as key padding mask
        pad_mask = torch.cat(
            [torch.zeros(B, 1, dtype=torch.bool, device=x.device),
             c == self.cfg.pad_id,
             x == self.cfg.pad_id], dim=1,
        )
        for blk in self.blocks:
            h = blk(h, key_padding_mask=pad_mask)
        h = self.ln(h)
        pooled = h[:, 0]  # summary slot
        return self.mu_head(pooled), self.logvar_head(pooled)


class Prior(nn.Module):
    def __init__(self, cfg: BurstConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = Embeddings(cfg.vocab_size, cfg.d_model, cfg.max_len + 32, cfg.pad_id)
        self.blocks = nn.ModuleList(
            TransformerBlock(cfg.d_model, cfg.n_heads, cfg.ff_mult, cfg.dropout)
            for _ in range(max(2, cfg.n_enc_layers // 2))
        )
        self.ln = nn.LayerNorm(cfg.d_model)
        self.summary = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.mu_head = nn.Linear(cfg.d_model, cfg.d_meaning)
        self.logvar_head = nn.Linear(cfg.d_model, cfg.d_meaning)

    def forward(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B = c.size(0)
        h_c = self.embed(c)
        summary = self.summary.expand(B, -1, -1)
        h = torch.cat([summary, h_c], dim=1)
        pad_mask = torch.cat(
            [torch.zeros(B, 1, dtype=torch.bool, device=c.device), c == self.cfg.pad_id],
            dim=1,
        )
        for blk in self.blocks:
            h = blk(h, key_padding_mask=pad_mask)
        h = self.ln(h)
        pooled = h[:, 0]
        return self.mu_head(pooled), self.logvar_head(pooled)


class RevelationDecoder(nn.Module):
    """The strict-bottleneck decoder.

    Input contract: (M ∈ ℝ^{B × d_meaning}, mask ∈ {0,1}^{B × L}).
    Strictly NO token-id input from x. Position embeddings + a per-position
    'revealed/masked' flag are the only positional cues.

    M is broadcast along the sequence and added to position embeddings;
    optionally we cross-attend to it (here: simple addition for v0 economy).
    """
    def __init__(self, cfg: BurstConfig):
        super().__init__()
        self.cfg = cfg
        self.pos_embed = nn.Embedding(cfg.max_len + 32, cfg.d_model)
        self.flag_embed = nn.Embedding(2, cfg.d_model)  # 0=masked, 1=revealed-position-but-content-hidden
        self.M_proj = nn.Linear(cfg.d_meaning, cfg.d_model)
        self.blocks = nn.ModuleList(
            TransformerBlock(cfg.d_model, cfg.n_heads, cfg.ff_mult, cfg.dropout)
            for _ in range(cfg.n_dec_layers)
        )
        self.ln = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size)

    def forward(self, M: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # mask: True if position is "revealed" (committed) — but the decoder still
        # does not see what was revealed; only that *something* was. This is the bottleneck.
        B, L = mask.shape
        pos = torch.arange(L, device=M.device)
        h = self.pos_embed(pos)[None].expand(B, -1, -1)
        flag = mask.long()
        h = h + self.flag_embed(flag)
        # Inject M as a global bias added at every position
        h = h + self.M_proj(M)[:, None, :]
        for blk in self.blocks:
            h = blk(h)
        h = self.ln(h)
        return self.head(h)


# ---------------------------------------------------------------------------
# Order-invariance loss
# ---------------------------------------------------------------------------
class OrderInvarianceLoss(nn.Module):
    """L_OI = ‖M1 − M2‖² / d_M.  Scale-normalized so λ_OI is comparable across configs."""
    def forward(self, M1: torch.Tensor, M2: torch.Tensor) -> torch.Tensor:
        diff = M1 - M2
        return (diff * diff).sum(dim=-1).mean() / M1.size(-1)


# ---------------------------------------------------------------------------
# Top-level model
# ---------------------------------------------------------------------------
class BurstDiffusion(nn.Module):
    def __init__(self, cfg: BurstConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = MeaningEncoder(cfg)
        self.prior_net = Prior(cfg)
        self.decoder_net = RevelationDecoder(cfg)
        self.oi_loss = OrderInvarianceLoss()

    # ------------------------------------------------------------------
    # Public methods used by tests
    # ------------------------------------------------------------------
    def encode_full(self, x: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x, c)

    def encode_partial(
        self, x: torch.Tensor, c: torch.Tensor, mask_revealed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Replace not-revealed token positions with mask_id
        x_partial = torch.where(mask_revealed, x, torch.full_like(x, self.cfg.mask_id))
        return self.encoder(x_partial, c)

    def prior(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.prior_net(c)

    def decode(self, M: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.decoder_net(M, mask)

    # ------------------------------------------------------------------
    # Forward / training step
    # ------------------------------------------------------------------
    @staticmethod
    def reparam(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = (0.5 * logvar).exp()
        return mu + std * torch.randn_like(std)

    def kl_two_gaussians(self, mu_q, logvar_q, mu_p, logvar_p) -> torch.Tensor:
        # KL( N(q) || N(p) )
        var_q = logvar_q.exp()
        var_p = logvar_p.exp()
        kl = 0.5 * (
            (logvar_p - logvar_q)
            + (var_q + (mu_q - mu_p).pow(2)) / var_p
            - 1.0
        )
        # Free bits per dim (Bowman et al. 2016 trick) — clamp KL_per_dim from below
        kl = torch.clamp(kl, min=self.cfg.free_bits / math.log(2.0) * math.log(2.0))
        return kl.sum(dim=-1).mean()

    def _sample_random_masks(self, B: int, L: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        """Two independent random reveal masks per sequence."""
        # Each mask reveals a random subset; subset size also random in [1, L-1]
        m1 = torch.zeros(B, L, dtype=torch.bool, device=device)
        m2 = torch.zeros(B, L, dtype=torch.bool, device=device)
        for b in range(B):
            t1 = torch.randint(1, max(2, L), (1,)).item()
            t2 = torch.randint(1, max(2, L), (1,)).item()
            p1 = torch.randperm(L, device=device)[:t1]
            p2 = torch.randperm(L, device=device)[:t2]
            m1[b, p1] = True
            m2[b, p2] = True
        return m1, m2

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> dict:
        B, L = x.shape
        device = x.device

        # 1. Encode full target → q(M | x, c)
        mu_q, logvar_q = self.encode_full(x, c)
        M = self.reparam(mu_q, logvar_q)

        # 2. Prior p(M | c)
        mu_p, logvar_p = self.prior(c)

        # 3. Sample two independent reveal masks
        mask1, mask2 = self._sample_random_masks(B, L, device)

        # 4. Decode (parallel CE on the not-revealed positions of each mask)
        logits1 = self.decode(M, mask1)  # (B, L, V)
        logits2 = self.decode(M, mask2)

        loss_rec1 = self._masked_ce(logits1, x, ~mask1)
        loss_rec2 = self._masked_ce(logits2, x, ~mask2)
        loss_rec = 0.5 * (loss_rec1 + loss_rec2)

        # 5. KL(q || p)
        loss_kl = self.kl_two_gaussians(mu_q, logvar_q, mu_p, logvar_p)

        # 6. Order-invariance: encode under each partial view, force consistency
        mu_a, _ = self.encode_partial(x, c, mask1)
        mu_b, _ = self.encode_partial(x, c, mask2)
        loss_oi = self.oi_loss(mu_a, mu_b)

        loss = loss_rec + self.cfg.beta_kl * loss_kl + self.cfg.lambda_oi * loss_oi
        return {
            "loss": loss,
            "loss_rec": loss_rec.detach(),
            "loss_kl": loss_kl.detach(),
            "loss_oi": loss_oi.detach(),
            "M_mu": mu_q.detach(),
        }

    @staticmethod
    def _masked_ce(logits: torch.Tensor, target: torch.Tensor, predict_mask: torch.Tensor) -> torch.Tensor:
        # Cross-entropy only over positions where predict_mask is True.
        if predict_mask.sum() == 0:
            return logits.sum() * 0.0
        B, L, V = logits.shape
        flat_logits = logits.reshape(-1, V)
        flat_tgt = target.reshape(-1)
        flat_mask = predict_mask.reshape(-1)
        sel_logits = flat_logits[flat_mask]
        sel_tgt = flat_tgt[flat_mask]
        return F.cross_entropy(sel_logits, sel_tgt)
