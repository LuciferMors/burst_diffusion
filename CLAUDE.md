<!-- genesis:auto -->

# Burst-Diffusion

Holistic-meaning diffusion language model. The whole-meaning latent M exists prior to the token sequence; tokens are revelation signals, not constituents. Trained to be invariant to revelation order.

## Project shape
- **Compute floor:** Mac CPU for development; **30 GPU-hours on a single Kaggle T4 (16GB)** for full training runs. Hard cap.
- **Output:** one paper-grade result with code + reproducible logs. Target venue: ICLR / NeurIPS workshop track first, then main track if results hold.
- **English-only:** every Sanskrit term (sphoṭa, vākyapadīya, nimitta) is translated in code, paper, and discussion. Burst = whole-meaning unit. Reveal = nimitta. Source theorist = "the Indian linguistic philosopher Bhartṛhari (~5th–6th c. CE)".

## Architecture (one-liner)
A fixed-dimensional **meaning latent M** is sampled from a prior conditioned on the prompt. Tokens are revealed in arbitrary order conditioned only on M (information bottleneck). An explicit **order-invariance loss** drives the model toward an M that does not depend on the order of revelation.

## Distinguishing claim vs MDLM / SEDD / D3PM
Existing masked-diffusion LMs denoise tokens in parallel but carry **no holistic latent**; their state is the partially-unmasked sequence itself. Burst-Diffusion factors out a global meaning state and constrains it to be revelation-order-invariant. This is a falsifiable architectural choice — it can be ablated by removing the order-invariance loss and the bottleneck.

## Standing instructions to Claude in this folder
- Genesis stack auto-loads (this file's first line is `<!-- genesis:auto -->`).
- Run `python3 ~/.claude/skills/genesis/orchestrator.py run` at session start.
- Use the closet/drawer compressor for vault retrieval — do not re-read the tree.
- TDD on every algorithm; no claim without a number on disk.
- Council escalation if two loop iterations fail to advance state.
- Never commit secrets, never push without explicit ask.
