# Phase 1 — Survey & Novelty Map

## Closest neighbors and the gap to each

| System | Year | Latent? | Order-invariance objective? | Bottleneck? | Gap to Burst-Diffusion |
|---|---|---|---|---|---|
| **AR Transformer** (GPT) | 2018+ | No | No | No | Sequential constitution — exact opposite of Burst |
| **XLNet** (Yang et al.) | 2019 | No | Permutation-AR factorization (implicit avg) | No | Permutes factorization order, no global latent |
| **Diffusion-LM** (Li et al.) | 2022 | Continuous per-token | No | No | Latents are per-position, not global |
| **D3PM** (Austin et al.) | 2021 | No | No | No | Discrete-token noise schedule, no latent |
| **σ-VAE / LatentLM** (Sun et al.) | 2024 | Continuous per-token, σ-fixed | No | No | Per-token latents + AR-over-latents; addresses *variance* collapse, not order |
| **MDLM** (Sahoo et al., NeurIPS 2024) | 2024 | No | No | No | Mask-and-denoise; SOTA simple discrete diffusion; no global latent |
| **SEDD** (Lou et al.) | 2024 | No | No | No | Score-entropy reformulation; no latent |
| **LLaDA** (Nie et al., ICLR 2025) | 2025 | No | No | No | 8B-scale masked diffusion competitive with LLaMA3-8B; pure denoising |
| **LaDiR** (Latent Diffusion Reasoner) | 2025 | Per-block VAE thought tokens | No | Partial (blockwise bidir attention) | Closest neighbor; per-block latents, not global; no OI loss |
| **Soft-Masked DLM** (IBM, ICLR 2026) | 2026 | No | No | No | Improves mask token by blending top-k predictions |
| **Any-Order GPT as MDM** | 2025 | No | Permutation-averaged AR (derived) | No | Theoretical equivalence framing; no global latent, no explicit OI loss on a state |
| **Burst-Diffusion (this work)** | 2026 | **Single global M** | **Explicit ‖M(π₁)−M(π₂)‖² loss** | **Strict (decoder sees only M + mask, never partial tokens)** | — |

## The novelty triangle (all three must hold simultaneously)
1. **Single fixed-dim global meaning latent M.** Not per-block (LaDiR), not per-position (Diffusion-LM, LatentLM), not absent (MDLM/SEDD/LLaDA/AR/XLNet/Soft-Mask).
2. **Explicit order-invariance loss** on M as a training objective: `λ_OI · 𝔼_{x, π₁≠π₂} ‖M(x, π₁) − M(x, π₂)‖²`. XLNet averages over permutations in its objective but does not constrain a *latent state* to be invariant.
3. **Strict information bottleneck.** Token decoder receives only `(M, mask_pattern)` — never the partially-revealed sequence. Forces M to carry all semantic information.

The combination is, to the best of this survey, unoccupied. **No claim of full priority** until a deeper Google Scholar pass on (a) "permutation-invariant latent language model", (b) "global latent masked diffusion", (c) "order-invariant VAE language model" — but each of those was either separately searched or covered by the table above.

## Risks the literature flags
1. **Latent collapse / posterior collapse** (well-documented in VAE-LMs since Bowman et al. 2016). Mitigation: free-bits, β-annealing, σ-VAE-style fixed-variance prior.
2. **Information capacity of fixed-dim latent.** A 512-d Gaussian latent has bounded mutual information with the target. For TinyStories (~250 tokens, vocab ~50K), back-of-envelope: 250 · log₂(50K) ≈ 4000 bits of target entropy; a 512-d latent at ~10 bits each ≈ 5120 bits — **plausible but tight**. Will need to monitor.
3. **Combinatorial cost of order-invariance sampling.** N! orderings; we sample 2 per step. Variance reduction via larger batch or rank-averaged loss.
4. **Bottleneck-driven training instability.** MDLM-style models converge faster because they have a partial-sequence shortcut. Removing it will slow convergence. Budget mitigation: smaller model, smaller dataset, warm-up with bottleneck disabled then ramp to enforce.

## Sources surveyed
- Sahoo et al., *Simple and Effective Masked Diffusion Language Models*, NeurIPS 2024 — https://arxiv.org/abs/2406.07524
- Lou et al., *Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution* (SEDD), ICML 2024
- Nie et al., *Large Language Diffusion Models* (LLaDA), ICLR 2025 — https://arxiv.org/abs/2502.09992
- Li et al., *Diffusion-LM Improves Controllable Text Generation*, NeurIPS 2022
- LaDiR (OpenReview, 2025) — https://openreview.net/forum?id=z5cPEZ4n6i
- Hersche et al., *Soft-Masked Diffusion Language Models*, ICLR 2026
- Sun et al., *Multimodal Latent Language Modeling with Next-Token Diffusion* (LatentLM), 2024 — https://arxiv.org/abs/2412.08635
- Yang et al., *XLNet*, NeurIPS 2019
- Austin et al., *Structured Denoising Diffusion in Discrete State-Spaces* (D3PM), NeurIPS 2021
- *Any-Order GPT as Masked Diffusion Model*, 2025 — https://arxiv.org/abs/2506.19935
- Eldan & Li, *TinyStories*, 2023 — proves narrative coherence at <100M params
