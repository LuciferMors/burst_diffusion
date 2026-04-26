# Kaggle T4 — paste-ready cells

Create a new Kaggle notebook, set Accelerator → GPU T4 ×1, and paste these cells in order.

---

### Cell 1 — clone repo + install
```bash
!git clone https://github.com/<you>/burst_diffusion.git /kaggle/working/burst
%cd /kaggle/working/burst
!pip install -q einops datasets tokenizers
```

If the repo isn't published yet, instead upload the project as a Kaggle Dataset and reference it via `/kaggle/input/burst-diffusion/`.

---

### Cell 2 — sanity check device
```python
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
```
Expected: `device Tesla T4`.

---

### Cell 3 — quick smoke (CPU-style, on GPU; ~3 min)
```bash
!python scripts/train_cpu_smoke.py
```
Confirms the install works end-to-end.

---

### Cell 4 — prepare TinyStories (one-time per dataset cache)
```bash
!python -c "from src.data import prepare_tinystories; prepare_tinystories(train_max_tokens=50_000_000, val_max_tokens=1_000_000, train_corpus_size=200_000)"
```
Wall-clock: ~30–60 min (dominated by HF download + BPE training). Checkpoint the resulting `data/` folder as a Kaggle Dataset to skip on later runs.

---

### Cell 5 — run R1: full Burst-Diffusion (6h budget)
```bash
!python scripts/train_t4.py --variant burst --steps 20000 \
    --batch_size 32 --seq_len 256 \
    --d_model 384 --d_meaning 256 \
    --n_enc_layers 6 --n_dec_layers 8 --n_heads 6 \
    --lambda_oi 1.0 --beta_kl 0.1 --free_bits 0.5 \
    --out_dir logs/burst
```

### Cell 6 — R2: ablation, no OI loss
```bash
!python scripts/train_t4.py --variant burst_no_oi --steps 20000 \
    --batch_size 32 --seq_len 256 --out_dir logs/burst_no_oi
```

### Cell 7 — R3: MDLM-style baseline (no latent, no OI, no bottleneck)
```bash
!python scripts/train_t4.py --variant mdlm --steps 20000 \
    --batch_size 32 --seq_len 256 --out_dir logs/mdlm
```

### Cell 8 — R4: AR Transformer baseline
```bash
!python scripts/train_t4.py --variant ar --steps 20000 \
    --batch_size 32 --seq_len 256 --out_dir logs/ar
```

---

### Cell 9 — final invariance evaluation (≤ 5 min)
```bash
!python scripts/eval_invariance.py --ckpt logs/burst/ckpt_final.pt \
    --val_bin data/val.bin --n_seqs 200 --k_orders 4
!python scripts/eval_invariance.py --ckpt logs/burst_no_oi/ckpt_final.pt \
    --val_bin data/val.bin --n_seqs 200 --k_orders 4
```

---

### Cell 10 — pull metrics into a dataframe for the paper
```python
import json, pathlib, pandas as pd
rows = []
for d in sorted(pathlib.Path("logs").iterdir()):
    p = d / "metrics.jsonl"
    if not p.exists(): continue
    last_eval = None
    for line in p.open():
        rec = json.loads(line)
        if "eval" in rec or "final" in rec:
            last_eval = rec
    inv = d / "invariance.json"
    inv = json.loads(inv.read_text()) if inv.exists() else {}
    rows.append({"variant": d.name,
                 **(last_eval.get("eval") or last_eval.get("final") or {}),
                 "M_cos": inv.get("M_cosine_mean"),
                 "M_dist": inv.get("M_dist_per_dim_mean")})
pd.DataFrame(rows)
```

This is the paper's headline table.

---

## Time budget summary

| Cell | Wall-clock | Cumulative |
|---|---|---|
| 4 (data prep) | 60 m | 1.0 h |
| 5 (Burst) | 6 h | 7.0 h |
| 6 (no-OI) | 6 h | 13.0 h |
| 7 (MDLM) | 5 h | 18.0 h |
| 8 (AR) | 5 h | 23.0 h |
| 9 (eval) | 0.2 h | 23.2 h |
| Slack | 6.8 h | 30.0 h ✓ |

If you have less than 30h, drop cells 6 and 7 in that order — the headline result needs only Burst (5) + AR (8) + invariance (9).
