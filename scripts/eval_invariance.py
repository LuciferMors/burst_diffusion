"""Evaluate the order-invariance of M for a trained Burst-Diffusion checkpoint.

For N held-out sequences, draw K independent random reveal masks per sequence,
encode under each, compute pairwise (cosine, sq-distance/dim) statistics.

Output goes to logs/<run>/invariance.json so the paper has a single number.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.burst import BurstDiffusion, BurstConfig
from src.data import PackedDataset, load_tokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--val_bin", default="data/val.bin")
    p.add_argument("--n_seqs", type=int, default=200)
    p.add_argument("--k_orders", type=int, default=4)
    p.add_argument("--seq_len", type=int, default=256)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg_dict = bundle["args"]  # contains the build args used for the run
    # Build the model from args/cfg used at training; assume vocab in checkpoint matches.
    cfg = BurstConfig(
        vocab_size=cfg_dict.get("vocab_size", 8000),
        max_len=cfg_dict.get("seq_len", 256),
        d_model=cfg_dict.get("d_model", 384),
        d_meaning=cfg_dict.get("d_meaning", 256),
        n_enc_layers=cfg_dict.get("n_enc_layers", 6),
        n_dec_layers=cfg_dict.get("n_dec_layers", 8),
        n_heads=cfg_dict.get("n_heads", 6),
    )
    model = BurstDiffusion(cfg).to(device)
    # We may have extra/missing keys for AR/MDLM ckpts — ignore those errors.
    missing, unexpected = model.load_state_dict(bundle["model"], strict=False)
    if missing or unexpected:
        print(f"[eval-inv] note: missing={len(missing)} unexpected={len(unexpected)} "
              "— ckpt is likely an ablation, results meaningful only for burst variants")
    model.eval()

    val_ds = PackedDataset(args.val_bin, seq_len=args.seq_len)
    cosines, dists = [], []
    with torch.no_grad():
        for _ in range(args.n_seqs):
            x = val_ds.sample(1).to(device)
            c = x[:, :0]
            Ms = []
            for _ in range(args.k_orders):
                B, L = x.shape
                t = torch.randint(1, max(2, L), (1,)).item()
                perm = torch.randperm(L, device=device)[:t]
                m = torch.zeros(B, L, dtype=torch.bool, device=device)
                m[0, perm] = True
                mu, _ = model.encode_partial(x, c, m)
                Ms.append(mu)
            for i in range(len(Ms)):
                for j in range(i + 1, len(Ms)):
                    cos = torch.nn.functional.cosine_similarity(Ms[i], Ms[j], dim=-1).mean().item()
                    d = ((Ms[i] - Ms[j]) ** 2).sum(-1).mean().item() / Ms[i].size(-1)
                    cosines.append(cos)
                    dists.append(d)

    res = {
        "ckpt": args.ckpt,
        "n_seqs": args.n_seqs,
        "k_orders": args.k_orders,
        "n_pairs": len(cosines),
        "M_cosine_mean": sum(cosines) / len(cosines),
        "M_cosine_min": min(cosines),
        "M_dist_per_dim_mean": sum(dists) / len(dists),
        "M_dist_per_dim_max": max(dists),
    }
    out_path = Path(args.ckpt).parent / "invariance.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
