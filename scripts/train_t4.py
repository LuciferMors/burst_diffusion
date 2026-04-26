"""Production T4 training entry point.

Variants (--variant flag):
  burst        — full Burst-Diffusion (M + bottleneck + OI loss)
  burst_no_oi  — ablation: λ_OI = 0
  burst_no_btl — ablation: bottleneck removed (use MDLM with M side-channel)
  ar           — autoregressive Transformer baseline
  mdlm         — MDLM-style masked-diffusion baseline
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.burst import BurstDiffusion, BurstConfig
from src.baselines import ARTransformer, MDLMBaseline
from src.data import prepare_tinystories, PackedDataset
from src.train_loop import TrainArgs, train


def build_model(variant: str, cfg: BurstConfig):
    if variant == "burst":
        return BurstDiffusion(cfg)
    if variant == "burst_no_oi":
        cfg2 = BurstConfig(**{**cfg.__dict__, "lambda_oi": 0.0})
        return BurstDiffusion(cfg2)
    if variant == "burst_no_btl":
        # The "no bottleneck" ablation = MDLM with optional latent side-channel.
        # For honesty we use a clean MDLM here and report the absence of M.
        return MDLMBaseline(cfg)
    if variant == "ar":
        return ARTransformer(cfg)
    if variant == "mdlm":
        return MDLMBaseline(cfg)
    raise ValueError(variant)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True,
                   choices=["burst", "burst_no_oi", "burst_no_btl", "ar", "mdlm"])
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--vocab_size", type=int, default=8000)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--d_model", type=int, default=384)
    p.add_argument("--d_meaning", type=int, default=256)
    p.add_argument("--n_enc_layers", type=int, default=6)
    p.add_argument("--n_dec_layers", type=int, default=8)
    p.add_argument("--n_heads", type=int, default=6)
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--seq_len", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--lambda_oi", type=float, default=1.0)
    p.add_argument("--beta_kl", type=float, default=0.1)
    p.add_argument("--free_bits", type=float, default=0.5)
    p.add_argument("--train_max_tokens", type=int, default=50_000_000)
    p.add_argument("--val_max_tokens", type=int, default=1_000_000)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    out_dir = args.out_dir or f"logs/{args.variant}"

    print(f"[t4] variant={args.variant}  device={args.device}  out={out_dir}")
    tok, train_bin, val_bin = prepare_tinystories(
        cache_dir=args.data_dir,
        vocab_size=args.vocab_size,
        train_max_tokens=args.train_max_tokens,
        val_max_tokens=args.val_max_tokens,
    )
    actual_vocab = tok.get_vocab_size()
    print(f"[t4] vocab={actual_vocab}")
    train_ds = PackedDataset(train_bin, seq_len=args.seq_len)
    val_ds = PackedDataset(val_bin, seq_len=args.seq_len)

    cfg = BurstConfig(
        vocab_size=actual_vocab,
        max_len=args.max_len,
        d_model=args.d_model,
        d_meaning=args.d_meaning,
        n_enc_layers=args.n_enc_layers,
        n_dec_layers=args.n_dec_layers,
        n_heads=args.n_heads,
        beta_kl=args.beta_kl,
        lambda_oi=args.lambda_oi,
        free_bits=args.free_bits,
    )
    model = build_model(args.variant, cfg)

    targs = TrainArgs(
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        warmup=args.warmup,
        out_dir=out_dir,
    )
    train(model, train_ds, val_ds, targs, device=args.device)


if __name__ == "__main__":
    main()
