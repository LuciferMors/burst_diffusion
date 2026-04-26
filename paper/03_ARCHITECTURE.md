# Burst-Diffusion — Architecture Specification (v0.1)

All Sanskrit terms are translated; this document is English-only.

## 1. Notation

- `c` — prompt / context (token sequence, possibly empty)
- `x = (x_1, …, x_N)` — target sequence, `x_i ∈ {1, …, V}`, plus a special `[MASK]` symbol
- `M ∈ ℝ^{d_M}` — the **meaning latent** ("burst"), single fixed-dim vector per sample
- `m ∈ {0, 1}^N` — reveal mask (1 = revealed, 0 = masked); the model has access to *positions* (always) but only to *values at revealed positions during training*; the decoder sees ONLY M and m, never the values
- `π : {1, …, N} → {1, …, N}` — a reveal order (permutation)
- `q_φ(M | x, c)` — encoder (sees full target during training)
- `p_θ(M | c)` — prior conditioned on prompt
- `p_ψ(x | M, m)` — token decoder ("revelation head"). **Strict bottleneck: no x-content, only M and m.**

## 2. Generative model (inference time)

```
Sample M ~ p_θ(M | c)             # one global meaning vector
Initialize m = 0  (all masked)
For step t = 1..T:
    For positions i where m_i = 0:
        sample x̂_i ~ p_ψ(x_i | M, m)
    Choose subset S to commit (e.g., top-confidence k positions); set m_i = 1 for i ∈ S
Return x̂
```

Crucially, the decoder **does not condition on x̂ committed so far** — only on M and the *positional* mask. This is the structural enforcement of "tokens reveal, do not constitute."

## 3. Training objective

For a training pair `(c, x)`:

1. Encode: `(μ, σ) = Encoder(x, c)`; sample `M ~ 𝒩(μ, σ²)` (re-param trick).
2. Sample two independent reveal-order *prefixes*: pick `t₁, t₂ ~ Uniform(1, N-1)`, sample two random permutations `π₁, π₂` of `{1..N}`, define masks `m₁, m₂` as the indicator of the first `tⱼ` positions of `πⱼ`.
3. Decode: get logits `ℓ_j = Decoder(M, m_j)` for `j ∈ {1, 2}`.
4. Reconstruction loss (parallel masked CE over masked positions):

   `L_rec = (1/2) Σ_j  CE(ℓ_j[¬m_j], x[¬m_j])`

5. KL to prior:

   `L_KL = β · KL( q_φ(M | x, c)  ‖  p_θ(M | c) )`

6. **Order-invariance loss.** Re-encode using each masked subsequence to obtain `M_j' = Encoder_partial(x ⊙ m_j, c)`:

   `L_OI = λ_OI · ‖ M_1' − M_2' ‖² / d_M`

   This forces the *partial-view encoder* to produce the same M regardless of which subset of x is revealed. (At inference time, M comes from the prior, so this loss shapes the encoder; the bottleneck shapes the decoder.)

7. Total: `L = L_rec + L_KL + L_OI`.

`β` follows free-bits + linear warm-up (Bowman et al. 2016 trick to prevent latent collapse). `λ_OI` is annealed from 0 to its target value over the first 10% of training so reconstruction can establish before invariance is enforced.

## 4. Module shapes (50M-parameter target for T4)

| Module | Type | Layers | d_model | Heads | Params (approx) |
|---|---|---|---|---|---|
| `Encoder_full` (x, c → M) | bidirectional Transformer | 6 | 384 | 6 | 12M |
| `Encoder_partial` (x⊙m, c → M̂) | bidirectional Transformer (shared params with full encoder, or separate) | 6 | 384 | 6 | 12M (or 0 if shared) |
| `Prior` (c → M) | small Transformer + MLP head | 4 | 384 | 6 | 6M |
| `Decoder` (M, m → token logits) | bidirectional Transformer with cross-attn to M | 8 | 384 | 6 | ~18M |
| `Embeddings` | shared token + position | — | 384 | — | ~2M (vocab 8K) |
| **Total** | — | — | — | — | **~50M** |

Decoder cross-attends to `M` (broadcast as a length-1 "memory"), self-attends over the `[MASK]` placeholders. **No token-id input flows into the decoder for revealed positions** — only the positional mask. (Variant in §6.)

## 5. Counterfactual ablations (these are the paper's causal claims)

| Ablation | Expected effect | Metric to measure |
|---|---|---|
| Remove `L_OI` (set `λ_OI = 0`) | M(π₁) and M(π₂) diverge → invariance metric drops | `cos(M_1', M_2')` ≪ 0.9 |
| Remove bottleneck (decoder also sees `x ⊙ m`) | Latent collapse → `KL ≈ 0`, M ignored | `KL`, plus mutual information probe |
| Remove both → reduces to a vanilla MDLM | Should match published MDLM PPL | Test PPL within 5% of MDLM at same params |
| Replace bidir attention in decoder with causal | AR baseline | Test PPL of AR-50M |

These four conditions, plus the full Burst-Diffusion model, form a 5-row table that is the empirical core of the paper.

## 6. Optional refinement: positional prompts vs hard masks

If the strict "decoder sees only M + binary mask" proves untrainable on this budget, we have a **soft variant** where the decoder additionally sees a tiny per-position hint (e.g., the previous and next *committed* token IDs only, no full window). This is documented as a fallback before hitting the T4; if we use it, it goes in the paper's "limitations" section as an honest weakening of the bottleneck claim.

## 7. Sanskrit term glossary (paper appendix)

| Sanskrit | Literal English | Used in this paper as |
|---|---|---|
| sphoṭa | "burst, sudden manifestation" | meaning latent M / "the burst" |
| nimitta | "occasion, sign, indicator" | revelation signal / token reveal step |
| Vākyapadīya | "On Sentence and Word" | Bhartṛhari's treatise (cited only in intro & appendix) |
| Bhartṛhari | (proper noun, philosopher's name) | retained as historical attribution |

The architecture, all variable names, all code, and all results in the paper use the English forms only.
