# T4 Budget Plan (30 GPU-hours total)

## Hardware reality
- Kaggle T4 (Tesla T4, 16 GB VRAM, ~8.1 TFLOPs FP32 / ~65 TFLOPs FP16)
- Per-session wall-clock cap: 9 hours (Kaggle's published limit)
- Weekly quota: 30 hours total — **this is our hard cap**
- Strategy: each run ≤ 6 GPU-hours; resume from checkpoint if stopped

## Model size choice
A 50M-param model on TinyStories (~50M tokens) sits at the published Eldan & Li sweet spot for narrative coherence emergence. We choose 50M as the headline size; if eval signals are noisy, fall back to 25M and double the runs.

## The 5-row ablation matrix (the paper's empirical core)

| # | Variant | What's removed vs full Burst | Estimated wall-clock |
|---|---|---|---|
| R1 | **Burst (full)** | — | 6 h |
| R2 | Burst − OI loss (`λ_OI = 0`) | order-invariance loss | 6 h |
| R3 | Burst − bottleneck (≈ MDLM) | global latent + bottleneck removed | 6 h |
| R4 | AR Transformer | causal LM, no diffusion at all | 5 h |
| R5 | MDLM (clean) | published baseline, sanity reference | 5 h |
| | **Total** | | **28 h** ✓ |

R3 and R5 are *almost* the same — R3 is the natural "no global latent" ablation of Burst, while R5 is the published baseline. We may collapse them into one if results agree; that frees 5h of headroom.

## Hyperparameters (default for all runs)
- batch size: 32
- seq_len: 256
- d_model: 384
- n_heads: 6
- n_enc_layers: 6
- n_dec_layers: 8
- d_meaning: 256
- vocab: 8K BPE
- LR: 3e-4 with 500-step linear warmup → cosine to 0
- AdamW (β1=0.9, β2=0.95, wd=0.01, grad-clip=1.0)
- steps: 20 000 (gives ~6h on T4 with this config; tunable)

## Per-run logging contract
Every run writes `logs/<variant>/`:
- `args.json` — exact configuration
- `metrics.jsonl` — per-step log + per-eval log (paper's training curves)
- `ckpt_step{N}.pt` every 5K steps (resumable)
- `ckpt_final.pt` — used by `scripts/eval_invariance.py`
- `invariance.json` — emitted by the evaluator

## Eval suite (post-training, ≤ 1h total)
- **Test perplexity** on TinyStories validation
- **Order-invariance**: cosine + sq-distance over 200 held-out sequences × 4 reveal orders (only for Burst variants)
- **Long-range coherence**: zero-shot — score generation continuations using a small judge prompt; scaled-down version of TinyStories GPT-judge protocol. (Optional/stretch — if a free judge isn't available, use perplexity-only.)

## Risk-vs-mitigation budget
- If R1 doesn't converge by step 5K: kill, debug, restart at smaller d_meaning. Reserved 4h slack.
- If validation PPL on R1 > 2× R4 (AR): paper still publishable as "negative result with positive structural properties" — order-invariance still demonstrated, with honest discussion.
- If gradient instabilities: enable mixed precision FP16 with loss-scale, lower LR to 1e-4.
