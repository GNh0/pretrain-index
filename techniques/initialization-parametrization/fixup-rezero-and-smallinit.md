---
id: fixup-rezero-and-smallinit
name: "Norm-Free & Warmup-Free Initialization Lineage (Fixup, SmallInit, ReZero, T-Fixup, Admin)"
category: initialization-parametrization
modalities:
  - modality-agnostic
era: 2019
summary: "Historical wave of analytical initializations and zero-initialized residual gates (Fixup, SmallInit/ScaleNorm, ReZero, T-Fixup, Admin) proving deep ResNets and 100-200 layer Transformers can train without LayerNorm or long LR warmups by keeping signal propagation near-identity at step 0."
optimizes:
  - stability
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Fixup
  - ReZero
  - T-Fixup
  - SmallInit
  - Admin
  - Norm-Free Init
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - stability
step_overhead: low
blast_radius: local-module
symptoms_addressed:
  - grad-norm-explosion
  - loss-spike
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - residual-skip-connections-and-unet-skips
  conflicts_with: []
  evolved_from:
    - xavier-kaiming-gpt2-residual-init
observations:
  - source_label: "Fixup Initialization (Zhang et al., 2019)"
    date: "2019-01"
    scale:
      params_total: "Deep ResNets (up to 10,000 layers) & Transformer translation"
      precision: "fp32"
    outcome: positive
    metric: "norm_free_depth_stability"
    delta: "Trained 10,000-layer ResNets and deep Transformers stably with zero normalization layers by scaling branch output weights by L^(-1/(2m-2)) and zero-initing final branch layers"
    notes: "Showed BatchNorm/LayerNorm are not strictly required for forward/backward signal stability at init."
    source_url: "https://arxiv.org/abs/1901.09321"
    locator: "Sections 2-4"
  - source_label: "Transformers without Tears (SmallInit / ScaleNorm, Nguyen & Salazar, 2019)"
    date: "2019-10"
    scale:
      params_total: "Transformer NMT benchmarks"
      precision: "fp32"
    outcome: positive
    metric: "nmt_convergence"
    delta: "Introduced FixNorm/ScaleNorm and SmallInit (shrinking weight init std to sqrt(2 / (5 * d))) to stabilize Pre-LN Transformer training on low- and high-resource tasks"
    notes: "SmallInit directly anticipated modern shrunken embedding/projection init practices."
    source_url: "https://arxiv.org/abs/1910.05895"
    locator: "Sections 3-4"
  - source_label: "ReZero is All You Need (Bachlechner et al., 2020)"
    date: "2020-03"
    scale:
      params_total: "Deep ResNets & 128-layer Transformers"
      precision: "fp32"
    outcome: positive
    metric: "convergence_speed_and_depth"
    delta: "Added a single zero-initialized scalar alpha=0 per residual branch (x + alpha * F(x)), converging stably in 100+ layer Transformers without LayerNorm or warmup"
    notes: "Direct ancestor of CaiT LayerScale (`layerscale-cait`) and AdaLN-Zero."
    source_url: "https://arxiv.org/abs/2003.04887"
    locator: "Sections 2-4"
  - source_label: "T-Fixup: Improving Transformer Optimization (Huang et al., ICML 2020)"
    date: "2020-05"
    scale:
      params_total: "Post-LN Transformers without warmup or LayerNorm"
      precision: "fp32"
    outcome: positive
    metric: "warmup_free_training"
    delta: "Scaled encoder projection weights by 0.67 * N^(-1/4) and input embeddings plus decoder projection weights by (9N)^(-1/4) so deep Transformers train stably without LR warmup or LayerNorm"
    notes: "Directly inspired Microsoft's DeepNorm scaling constants."
    source_url: "https://proceedings.mlr.press/v119/huang20f.html"
    locator: "Section 3-4"
  - source_label: "Admin: Understanding the Difficulty of Training Transformers (Liu et al., 2020)"
    date: "2020-04"
    scale:
      params_total: "Deep Post-LN Transformers (up to 60L)"
      precision: "fp32"
    outcome: positive
    metric: "post_ln_stability"
    delta: "Diagnosed Post-LN gradient imbalance via adaptive residual amplification (Admin) initialized from empirical step-0 branch output variances"
    notes: "Showed stabilizing early residual variance removes the need for delicate Post-LN warmup hacks."
    source_url: "https://arxiv.org/abs/2004.08249"
    locator: "Sections 3-4"
assumptions:
  relies_on:
    - "Ensuring each residual block behaves close to the identity map at step 0 eliminates exploding/vanishing gradients without requiring LayerNorm or long LR warmups."
  why_it_stalled: "In multi-trillion-token frontier LLM pre-training, norm-free initialization alone cannot prevent mid/late-run activation drift and outlier amplification under large AdamW updates—so modern stacks combine residual scaling with Pre-LN/Sandwich-LN + RMSNorm + QK-Norm + muP."
sources:
  - title: "Fixup Initialization: Residual Learning Without Normalization"
    url: "https://arxiv.org/abs/1901.09321"
    kind: paper
  - title: "Transformers without Tears: Improving the Normalization of Self-Attention"
    url: "https://arxiv.org/abs/1910.05895"
    kind: paper
  - title: "ReZero is All You Need: Fast Convergence at Large Depth"
    url: "https://arxiv.org/abs/2003.04887"
    kind: paper
  - title: "Improving Transformer Optimization Through Better Initialization (T-Fixup)"
    url: "https://proceedings.mlr.press/v119/huang20f.html"
    kind: paper
  - title: "Understanding the Difficulty of Training Transformers (Admin)"
    url: "https://arxiv.org/abs/2004.08249"
    kind: paper
---

## Problem & Motivation

Between 2019 and 2020, deep Transformers routinely exploded at step 0 without delicate learning-rate warmup schedules, and many researchers wondered whether `LayerNorm` itself was actually necessary—or merely a band-aid masking poor residual initialization. Five closely related papers proved that **analytical residual initialization alone** guarantees clean step-0 signal propagation across 100–10,000 layers without normalization or long warmups:

- **Fixup (2019):** Zero-init final branch layer + depth-dependent weight scaling `L^(-1/(2m-2))` for `m`-layer branches.
- **SmallInit / ScaleNorm (2019):** Shrunk weight variance `std = sqrt(2 / (5 * d))` paired with simplified norm scaling.
- **ReZero (2020):** Single zero-initialized scalar gate `alpha = 0` on every residual branch (`x + alpha * F(x)`).
- **T-Fixup (2020):** Transformer-specific analytical `O(N^(-1/4))` init scaling across `W_V, W_O, W_1, W_2` enabling warmup-free, norm-free Transformers.
- **Admin (2020):** Diagnosed Post-LN variance amplification and introduced residual weight multipliers initialized from measured step-0 activation stds.

## Mechanism & Clean-Room Architecture

All five techniques enforce one core invariant at step 0: **the Jacobian of the entire residual stack stays close to the identity matrix (`d x_L / d x_0 ≈ I`), and the expected norm of every block's initial update `||F_l(x_l)||` shrinks with depth `L` so cumulative growth stays `O(1)`**.

- **ReZero:** Adds one learnable scalar `alpha_l = 0` per sub-layer: `x = x + alpha_l * F_l(x)`. Trivial to implement, direct ancestor of `layerscale-cait` (`gamma` per channel initialized to `1e-5`) and DiT's `AdaLN-Zero`.
- **T-Fixup:** For an encoder-decoder stack of depth `N` (Huang et al., ICML 2020), scales encoder projection weights (`W_V, W_O, W_1, W_2`) by `0.67 * N^(-1/4)` and scales input embeddings plus decoder projection weights (`W_V, W_O, W_1, W_2`) by `(9N)^(-1/4)`—ensuring Adam step updates remain `O(1)` total across depth at step 0. (In decoder-only stacks, apply `(9N)^(-1/4)` consistently to `embed` and `V, O, FFN` weights.)
- **Fixup / SmallInit:** Scales branch weights down analytically by depth (`Fixup`) or initializes embedding/linear projections smaller than standard Xavier (`SmallInit`: `sqrt(2 / (5d))`).

```python
import math
import torch
import torch.nn as nn


class ReZeroResidual(nn.Module):
    """ReZero (Bachlechner et al., 2020): zero-init scalar gate per residual branch."""

    def __init__(self, init_val: float = 0.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(init_val)))

    def forward(self, x: torch.Tensor, sublayer_out: torch.Tensor) -> torch.Tensor:
        return x + self.alpha.to(x.dtype) * sublayer_out


@torch.no_grad()
def apply_t_fixup_init_(blocks: nn.ModuleList, embed: nn.Embedding | None = None):
    """T-Fixup style decoder-depth scaling on embeddings, V, O, and FFN weights (no LayerNorm / no warmup)."""
    n_layers = len(blocks)
    scale = (9.0 * max(1, n_layers)) ** -0.25
    if embed is not None:
        d = embed.embedding_dim
        nn.init.normal_(embed.weight, mean=0.0, std=d ** -0.5)
        embed.weight.mul_(scale)
    for block in blocks:
        for attr in ("v_proj", "o_proj", "w_gate", "w_up", "w_down", "fc_in", "fc_out"):
            layer = getattr(block, attr, None)
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                layer.weight.mul_(scale)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Step-0 stability != Trillion-token stability:** Fixup, ReZero, and T-Fixup brilliantly stabilize *initialization*—but without online normalization (`RMSNorm`, `QK-Norm`, `Sandwich-LN`) or hyperspherical constraints (`nGPT`), activations and attention logits still drift unchecked over hundreds of billions of AdamW steps! Today, these ideas live on *inside* normalized models (`gpt2` residual init, `layerscale-cait`, `AdaLN-Zero`, `deepnorm`).
- **Weight decay kills `ReZero.alpha`:** Just like `layerscale-cait`, exclude `alpha` from decoupled weight decay—otherwise decay constantly pulls every sub-layer gate back toward `0`.
- **Zero-init inner dead step (`ReZero`):** When `alpha = 0.0`, on step 0 the gradients of all weights *inside* `F_l` are strictly `0.0` (only `alpha.grad` is non-zero). On step 1, `alpha` moves off zero and normal learning begins. Do NOT interpret zero step-0 gradients inside `F_l` as a broken backward graph!
- **T-Fixup encoder vs encoder-decoder scaling:** For an `N`-layer encoder-decoder Transformer (Huang et al., ICML 2020), encoder projection weights use `0.67 * N^(-1/4)` while input embeddings and decoder projection weights use `(9N)^(-1/4)` (decoder-only stacks follow the `(9N)^(-1/4)` rule). Always double-check your stack topology before copying a constant.

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `ReZero alpha_init` | `0.0` | Scalar per sub-layer | Exact identity at step 0 |
| `T-Fixup scale` | `(9 * N)^(-1/4)` (dec/embed) / `0.67 * N^(-1/4)` (enc) | Stack depth `N` | Keeps total Adam update `O(1)` |
| `SmallInit std` | `sqrt(2 / (5 * d))` | Width `d` | Prevents early attention saturation |
| `weight_decay` on `alpha` | `0.0` | Strictly exclude | Prevents gating blocks shut |

## 100-Step Smoke Test

1. On step 0, verify `rms(x_L)` equals `rms(x_0)` (within `1.0× – 1.2×` for ReZero/Fixup/T-Fixup)—zero exponential blowup across 100+ layers.
2. For ReZero, assert `alpha.grad != 0` on step 0, and confirm inner sub-layer weight grads become non-zero on **step 1** (once `alpha != 0`).
3. Watch attention logit max and residual stream RMS past step 100—if norms climb rapidly without bound, pair with `pre-ln-rmsnorm` / `qk-norm` rather than running purely norm-free.

## When NOT to Use

- **Production multi-trillion-token LLM pre-training without online normalization:** Purely norm-free init cannot prevent late-run outlier/logit explosion under large AdamW/Muon updates. Use `pre-ln-rmsnorm` + `sandwich-ln-and-peri-ln` + `qk-norm` + `mup-and-completep` (or `u-mup-unit-scaled-parametrization`).
- **FP8 / FP4 low-precision pre-training:** Unbounded residual growth without normalization breaks tight low-bit dynamic ranges quickly.
