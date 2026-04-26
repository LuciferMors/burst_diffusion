# Burst-Diffusion

A discrete-token language model whose generation is causally driven by a **single fixed-dimensional global meaning latent**, trained to be invariant to the order in which target tokens are revealed during training. The token decoder is connected to the latent through a strict information bottleneck: it sees only `(M, mask)` — never the partially-revealed token sequence.

This is a literal architectural instantiation of Bhartṛhari's 5th–6th century claim (in *On Sentence and Word*) that meaning is an indivisible whole revealed by — not constituted by — its sequential phonemic expression. Modern translation: **meaning is a global state; tokens are local revelations of that state, not its building blocks.** Autoregressive language models reverse this; Burst-Diffusion does not.

## Status

Early-stage research codebase. Architecture + tests + CPU smoke + Kaggle T4 plan are in place; full T4 training is the next step.

| Component | Status |
|---|---|
| Phase 0 objective + Phase 1 survey | ✓ `paper/01_OBJECTIVE.md`, `paper/02_SURVEY.md` |
| Architecture spec | ✓ `paper/03_ARCHITECTURE.md` |
| TDD test suite | ✓ 15 / 15 pass on Mac CPU (≈3 s) |
| CPU smoke run | ✓ `scripts/train_cpu_smoke.py` (passes 7.4× chance baseline in 10 s) |
| AR + MDLM baselines | ✓ `src/baselines.py` |
| TinyStories data pipeline | ✓ `src/data.py` |
| 30 GPU-h Kaggle T4 plan | ✓ `paper/04_BUDGET.md`, `KAGGLE.md` |
| Real T4 training run | ☐ pending |
| Paper draft | ✓ skeleton at `paper/05_PAPER_SKELETON.md` |

## Quick start (Mac CPU)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch einops datasets tokenizers pytest numpy
python -m pytest tests/ -q          # 15 tests, ~3 s
python scripts/train_cpu_smoke.py    # 10 s end-to-end smoke
```

## Kaggle T4 (production)

See `KAGGLE.md` for paste-ready notebook cells. Total budget: 30 GPU-hours covering 5 runs (full Burst, two ablations, MDLM baseline, AR baseline) plus invariance evaluation.

Author Kaggle account: **Rishivhare**.
GitHub: **LuciferMors**.

## Repo layout

```
src/
  burst.py        # BurstDiffusion model + OrderInvarianceLoss
  baselines.py    # ARTransformer, MDLMBaseline (param-matched)
  data.py         # TinyStories BPE tokenizer + pretokenized binary
  train_loop.py   # uniform training loop (used by all variants)
scripts/
  train_cpu_smoke.py   # toy task, runs in seconds on Mac CPU
  train_t4.py          # production entry, --variant flag for ablations
  eval_invariance.py   # post-training M-invariance metric
tests/
  test_burst.py        # architecture + OI loss + causal ablation
  test_baselines.py    # AR + MDLM smoke
paper/
  01_OBJECTIVE.md
  02_SURVEY.md
  03_ARCHITECTURE.md
  04_BUDGET.md
  05_PAPER_SKELETON.md
KAGGLE.md
```

## License

To be added (default MIT until specified otherwise).
