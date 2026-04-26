# Phase 0 — Research Objective

## Research objective (one sentence)
Build and empirically validate a discrete-token language model in which a single fixed-dimensional **meaning latent M** is the sole causal source of the generated sequence — trained to be invariant to the order in which target tokens are revealed during training, and connected to the token decoder through a strict information bottleneck.

## Theoretical inspiration (translated)
The 5th–6th century Indian linguistic philosopher Bhartṛhari, in his treatise "On Sentence and Word" (the *Vākyapadīya*), argued that linguistic meaning is not built up from atomic units (phonemes, words). Instead, an indivisible "whole-meaning unit" (Sanskrit: *sphoṭa*, English: a **meaning burst**) exists prior to its sequential phonemic expression; the phoneme sequence is merely the **occasion** (Sanskrit: *nimitta*, English: **revelation signal**) through which the meaning becomes manifest, not its constituent.

Modern translation: **meaning is a global state; tokens are local revelations of that state, not its building blocks.** Autoregressive (AR) language models reverse this — they construct meaning token by token. Burst-Diffusion is a literal architectural instantiation of the older view.

## Success criteria (binary, falsifiable)
1. End-to-end training pipeline runs on Mac CPU on a tiny model (~1–2M params) and converges on a toy corpus.
2. Same pipeline runs on Kaggle T4 (16GB) on a 50M-param model trained on TinyStories.
3. **Perplexity criterion:** Burst-Diffusion-50M achieves test perplexity ≤ 1.5× a parameter-matched AR Transformer baseline trained on the same tokens.
4. **Order-invariance criterion:** mean cosine similarity between `M(x, π₁)` and `M(x, π₂)` for two independent random reveal orders of the same held-out target sequence x is ≥ 0.9.
5. **Causal ablations:**
   - Removing the order-invariance loss → invariance metric drops to chance (≤ 0.5).
   - Removing the information bottleneck (decoder also conditioned on partial sequence) → M becomes ignorable (KL(q∥p) → 0 OR mutual information I(M; x | partial) → 0).
6. **Coherence criterion (stretch):** matches or beats AR-50M on a long-range coherence eval (TinyStories GPT-judge framework, or Hellaswag-style consistency probe).
7. Submission-grade paper draft in `paper/`.

## Initial hypotheses (numbered, distinguishable, testable)
- **H1.** Without the order-invariance loss, M will fit the marginal token distribution of the most-revealed-early positions and lose the holistic property.
- **H2.** Without the information bottleneck (decoder seeing partial sequence), M will collapse (posterior collapse / latent ignored), reproducing existing latent-LM failure mode.
- **H3.** With both (bottleneck + OI loss), M will be a usable, manipulable, order-invariant meaning representation, and the model will be competitive in perplexity.
- **H4.** Burst-Diffusion will lose to AR on local fluency at fixed compute but gain on long-range coherence — predicted by the architecture (M is global; AR is greedy-local).

## Known unknowns (going into Phase 1)
- Latent capacity: how big does M need to be for a 256-token TinyStories sample? (start: dim_M = 256–512)
- Optimization stability: VAE-style latent collapse is a real risk; need β-annealing and/or free-bits.
- The order-invariance loss has combinatorial sampling cost; are 2 random orderings per step sufficient signal?
- Inference-time sampling of M: ancestral sample from p(M|c), then decode in any order. Does temperature on M matter more than temperature on tokens?
