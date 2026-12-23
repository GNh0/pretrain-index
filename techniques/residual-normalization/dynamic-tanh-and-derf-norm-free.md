---
id: dynamic-tanh-and-derf-norm-free
name: "Normalization-Free Pointwise Replacements: Dynamic Tanh (DyT) & Dynamic erf (Derf)"
category: residual-normalization
modalities:
  - modality-agnostic
  - vision
  - text
era: 2025
summary: "Replaces token-wide statistical reductions (LayerNorm/RMSNorm) with bounded elementwise S-curves—DyT(x) = gamma * tanh(alpha * x) + beta and Derf(x) = gamma * erf(alpha * x + s) + beta—matching or beating normalized Transformers while removing reduction synchronization overhead."
optimizes:
  - systems-throughput
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - DyT
  - Dynamic Tanh
  - Derf
  - Dynamic erf
  - Transformers without Normalization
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
  - low-mfu
  - loss-spike
edges:
  requires: []
  synergizes_with:
    - qk-norm
  conflicts_with:
    - ngpt-hyperspherical-transformer
  evolved_from:
    - pre-ln-rmsnorm
observations:
  - source_label: "Transformers without Normalization (Zhu et al., CVPR 2025)"
    date: "2025-03"
    scale:
      params_total: "ViT, ConvNeXt, DiT, speech, DNA, and LLaMA 7B-70B"
      precision: "bf16"
    outcome: positive
    metric: "accuracy_perplexity_and_throughput"
    delta: "Matched or outperformed LayerNorm/RMSNorm across vision, diffusion, speech, DNA, and LLM pre-training while eliminating mean/variance token reductions"
    notes: "Showed learned LayerNorm mappings closely resemble S-shaped tanh curves in practice; LLMs required tuning initial alpha_0 carefully."
    source_url: "https://arxiv.org/abs/2503.10622"
    locator: "Sections 3-5"
  - source_label: "Stronger Normalization-Free Transformers (Chen et al., CVPR 2026)"
    date: "2025-12"
    scale:
      params_total: "Vision, diffusion, speech, DNA, and GPT-2 124M (OpenWebText)"
      precision: "bf16"
    outcome: positive
    metric: "accuracy_and_loss_vs_dyt"
    delta: "Dynamic erf (erf(alpha * x + s)) consistently outperformed both LayerNorm/RMSNorm and DyT across multiple modalities, and matched LayerNorm val loss (2.94 vs DyT 2.97) on GPT-2 124M (OpenWebText)"
    notes: "Identifies point-wise boundedness, zero-centeredness, smoothness, and scaling as key properties behind norm-free stability."
    source_url: "https://arxiv.org/abs/2512.10938"
    locator: "Sections 3-4"
assumptions:
  relies_on:
    - "The primary empirical benefit of LayerNorm/RMSNorm comes from smooth S-curve outlier squashing rather than exact per-token variance statistics."
    - "Initial scale alpha_0 keeps pre-activations near the linear region of tanh/erf during step-0 warmup."
  why_it_stalled: "In large-scale LLM pre-training with aggressive LRs, FP8, or massive outlier spikes, pointwise curves lack hard token-wise variance normalization and show higher sensitivity to alpha_0 and outlier distribution shifts."
sources:
  - title: "Transformers without Normalization"
    url: "https://arxiv.org/abs/2503.10622"
    kind: paper
  - title: "Stronger Normalization-Free Transformers"
    url: "https://arxiv.org/abs/2512.10938"
    kind: paper
---

## Problem & Motivation

Every `LayerNorm` and `RMSNorm` executes a **cross-feature reduction** (`mean` and/or `variance` across `d_model`) for every token in every layer—requiring warp shuffles, synchronization barriers, and HBM round-trips for statistics that are surprisingly redundant. Inspecting trained Transformers reveals that LayerNorm's input-output scatter plot naturally traces a **tanh-like S-shape**: linear for typical activations near `0`, smoothly saturating extreme outliers.

**Dynamic Tanh (DyT)** (CVPR 2025) and its follow-up **Dynamic erf (Derf)** (CVPR 2026) replace statistical reductions altogether with a single elementwise bounded S-curve containing learnable scalar shaping parameters plus standard per-channel affine parameters.

## Mechanism & Clean-Room Architecture

- **DyT:** `y = gamma * tanh(alpha * x) + beta` (drop `beta` when replacing bias-free `RMSNorm`).
- **Derf:** `y = gamma * erf(alpha * x + s) + beta`, adding a learnable scalar shift `s` (initialized at `0.0`) and switching from `tanh` to the Gaussian error function `erf`, whose transition and saturation profile improve generalization across modalities.

Because both ops are **purely elementwise**, they eliminate all cross-channel reductions, parallelize trivially across arbitrary tensor layouts, and achieve dramatic kernel speedups especially at small batch sizes or latency-bound inference.

```python
import torch
import torch.nn as nn


class DynamicTanh(nn.Module):
    """Elementwise DyT drop-in replacement for RMSNorm/LayerNorm."""

    def __init__(self, d_model: int, alpha_init: float = 0.5, use_bias: bool = False):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha_init))
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model)) if use_bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.tanh(self.alpha * x) * self.weight
        return y + self.bias if self.bias is not None else y


class DynamicErf(nn.Module):
    """Elementwise Derf drop-in replacement for RMSNorm/LayerNorm."""

    def __init__(self, d_model: int, alpha_init: float = 0.5, s_init: float = 0.0, use_bias: bool = False):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(alpha_init))
        self.s = nn.Parameter(torch.tensor(s_init))
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model)) if use_bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.erf(self.alpha * x + self.s) * self.weight
        return y + self.bias if self.bias is not None else y
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **LLM `alpha_init` sensitivity (especially attention vs FFN norms):** While ViTs and DiTs tolerate `alpha_init = 0.5` easily across all layers, LLMs are noticeably more sensitive—attention pre-norms often prefer larger `alpha_init` (e.g., `0.5 – 0.8`) than FFN pre-norms, and wide models may need lower `alpha_init` (`0.1 – 0.5`) to avoid early `tanh`/`erf` saturation.
- **Weight decay must be `0.0` on `alpha`, `s`, `weight`, and `bias`:** Applying decoupled weight decay to `alpha` pushes it toward `0.0`, completely zeroing out the entire sub-layer!
- **Saturation kills gradients if LR spikes:** Once `|alpha * x| > 3.5`, `tanh'` and `erf'` collapse toward zero—unlike RMSNorm which always maintains non-zero radial projection gradients inside the orthogonal complement. Keep `alpha` in FP32 master parameters and monitor saturation fraction during warmup.
- **Verify `torch.erf` throughput on your GPU:** Older or unfused backends can execute `torch.erf` slightly slower than fast `tanh.approx` PTX intrinsics; benchmark both in `torch.compile` / Triton before assuming Derf is faster than DyT on your exact hardware.
- **Bias-free LLMs:** When replacing `RMSNorm`, disable `beta` (`use_bias=False`) to preserve architectural conventions (or test with bias explicitly).

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `alpha_init` | `0.5` (ViT/DiT) / `0.2 – 0.8` (LLM) | Smaller for wider/deeper LLMs | Sets linear-vs-saturating threshold |
| `s_init` (Derf) | `0.0` | Learnable scalar | Breaks strict odd symmetry when helpful |
| `weight_decay` | `0.0` | Exclude `alpha`, `s`, `weight`, `bias` | Prevents zeroing out layer outputs |
| `qk_norm` | Keep enabled if unstable | Or test DyT/Derf on Q/K separately | Prevents attention logit blowup |

## 100-Step Smoke Test

1. Log the fraction of activations with `|alpha * x| > 3.0` (saturation fraction) at step 10 and step 100: it should stay small (`< 1–5%`), not jumping to `50%`.
2. Verify `alpha.grad` is non-zero and `alpha` tracks activation scale smoothly across layers (earlier layers usually stay smaller than deeper layers).
3. Compare step-0 and step-100 loss directly against `pre-ln-rmsnorm` at identical LR; if loss diverges early, halve `alpha_init`.

## When NOT to Use

- **Frontier `100B+` FP8/FP4 runs lacking dedicated norm-free sweeps:** Pointwise S-curves lack exact per-token variance guarantees; stick with `sandwich-ln-and-peri-ln` + `zero-centered-rmsnorm` + `qk-norm` when compute risk tolerance is low.
- **Networks relying on exact hyperspherical geometry:** Do not mix with `ngpt-hyperspherical-transformer`.
