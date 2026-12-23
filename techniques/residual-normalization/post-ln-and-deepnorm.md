---
id: post-ln-and-deepnorm
name: Post-LN Instability, Pre-LN Transition & DeepNorm (1,000-Layer Scaling)
category: residual-normalization
modalities:
  - modality-agnostic
era: 2017
summary: "Historical lineage explaining why the original 2017 Post-LN Transformer suffered gradient explosion without long warmups, why Pre-LN replaced it (at the cost of deep residual variance growth), and how DeepNorm/Peri-LN/Sandwich-LN restore stable deep residual scaling."
optimizes:
  - stability
evidence_tier: T1_replicated_ablation
aliases:
  - Post-LN
  - DeepNorm
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
step_overhead: low
blast_radius: local-module
symptoms_addressed:
  - grad-norm-explosion
  - loss-spike
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
    - qk-norm
  conflicts_with: []
  evolved_from:
    - residual-skip-connections-and-unet-skips
observations:
  - source_label: "On Layer Normalization in the Transformer Architecture (Xiong et al., ICML 2020)"
    date: "2020-02"
    scale:
      params_total: "Transformer Base/Large"
      precision: "fp32/fp16"
    outcome: positive
    metric: "gradient_norm_at_init"
    delta: "Proved mathematically that Post-LN produces O(1) expected gradients near the output layer at initialization independent of depth (causing instability without careful LR warmup), whereas Pre-LN scales gradients smoothly as O(1/sqrt(L))"
    notes: "Cemented Pre-LN as the default Transformer layout from 2020 onward."
    source_url: "https://arxiv.org/abs/2002.04745"
    locator: "Section 3-4, Theorem 1-2"
  - source_label: "DeepNet: Scaling Transformers to 1,000 Layers (Wang et al., Microsoft)"
    date: "2022-03"
    scale:
      params_total: "Up to 1,000-layer deep Transformers"
      precision: "fp16/bf16"
    outcome: positive
    metric: "max_trainable_depth"
    delta: "Scaled Post-LN cleanly to 1,000 layers without divergence by scaling the residual branch by alpha=(2N)^(1/4) and shrinking sublayer projection init by beta=(8N)^(-1/4)"
    notes: "Showed Post-LN's higher representational capacity can be stabilized via strict update-bound scaling (published 2022, grouped here with 2017 Post-LN for historical continuity); modern models (Gemma 2/3, OLMo 2) instead adopt Sandwich/Peri-LN (Pre-LN + post-sublayer RMSNorm inside the residual branch) to get both Pre-LN gradient flow and bounded residual variance."
    source_url: "https://arxiv.org/abs/2203.00555"
    locator: "Section 3, Table 1-2"
assumptions:
  relies_on:
    - "Unscaled Post-LN fails because LayerNorm sits ON the residual highway, attenuating deep gradient paths."
  why_it_stalled: "Pure DeepNorm saw limited LLM adoption compared to Pre-LN + Sandwich/Peri-LN + QK-Norm because Pre-LN is simpler to tune under AdamW/Muon and pairs cleanly with modern width/depth scaling."
sources:
  - title: "On Layer Normalization in the Transformer Architecture"
    url: "https://arxiv.org/abs/2002.04745"
    kind: paper
  - title: "DeepNet: Scaling Transformers to 1,000 Layers"
    url: "https://arxiv.org/abs/2203.00555"
    kind: paper
---

## Mechanism

Where you place normalization relative to the residual addition (`+`) fundamentally dictates gradient propagation and activation growth across depth `L`:

1. **Post-LN (Original 2017 Transformer):** `x_{l+1} = Norm(x_l + F(x_l))`. High per-layer expressiveness, but `Norm` sits directly on the residual highway—multiplying backpropagated gradients through `L` Jacobian factors and causing extreme early-layer gradient explosion unless LR warmup is tiny and slow.
2. **Pre-LN (2019–2024 default):** `x_{l+1} = x_l + F(Norm(x_l))`. Preserves a clean identity residual highway, enabling fast convergence—but causes the residual stream norm `||x_l||` to grow as `O(sqrt(L))` to `O(L)`, making late layers progressively weaker ("curse of depth") and triggering spikes at `7B–32B`.
3. **DeepNorm (2022):** Fixes Post-LN by up-scaling the residual skip `x_{l+1} = Norm(alpha * x_l + F(x_l))` with `alpha = (2L)^(1/4)` and down-scaling `W_V, W_O, W_1, W_2` init by `beta = (8L)^(-1/4)`, keeping total model update `||ΔF|| = O(1)`.
4. **Sandwich-LN / Peri-LN (2024–2025 Gemma 2/3 & OLMo 2 synthesis):** Places `RMSNorm` both **before** and **after** `F` *inside* the residual branch: `x_{l+1} = x_l + Norm_post(F(Norm_pre(x_l)))` (or OLMo 2's post-sublayer `x_{l+1} = x_l + Norm(F(x_l))`). Keeps the clean Pre-LN identity highway while strictly bounding every sub-layer's contribution!

## Minimal Clean-Room Pseudocode

```python
# Modern Sandwich-LN / Peri-LN (Gemma 2/3): keeps identity highway AND bounds sublayer outputs
def sandwich_block(x, pre_norm, post_norm, sublayer):
    return x + post_norm(sublayer(pre_norm(x)))
```

## Hyperparameter Knobs & Safe Defaults

- For `< 1B` models: standard `pre-ln-rmsnorm` + `qk-norm` is simplest and fastest.
- For deep `7B–100B+` models showing late-layer norm growth or spikes: switch to **Sandwich-LN / Peri-LN** (`pre_norm` + `post_norm` inside the residual branch) or OLMo 2's post-sublayer RMSNorm.

## 100-Step Smoke Test

- Plot per-layer residual stream RMS `rms(x_l)` from layer `0` to layer `L-1` at step 100 and step 1,000: under Sandwich-LN or DeepNorm, RMS growth across depth should remain smooth and controlled (not spiking by `10×–100×` in the final layers).

## Tradeoffs, Failure Modes & Scale Behavior

- Sandwich-LN adds 2 tiny elementwise RMSNorm passes per block (~1–2% overhead) while eliminating one of the main sources of 32B+ divergence documented in OLMo 2 and Gemma 2/3.
