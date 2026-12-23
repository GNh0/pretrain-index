---
id: xielu-trainable-activation
name: "xIELU (Expanded Integral of ELU) Trainable Activation"
hardware_backends: [hardware-agnostic, cuda-ampere-ada]
category: ffn-activations
modalities:
  - text
  - modality-agnostic
era: 2024
summary: "Derives a piecewise trainable activation function via gradient-first integration, yielding a quadratic positive branch and an ELU-like negative branch with learnable per-layer scalars so deeper layers can adaptively tune non-linearity and sparsity."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - xIELU
  - Expanded Integral of ELU
  - Trainable xIELU
scale_regimes:
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - systems-throughput
step_overhead: high-unless-fused
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
    - qk-norm
  conflicts_with: []
  evolved_from:
    - gelu-and-silu-smooth-activations
    - relu-squared-activation
observations:
  - source_label: "Deriving Activation Functions Using Integration (Huang & Schlag, 2024)"
    date: "2024-11"
    scale:
      params_total: "Language modeling & vision backbones"
      precision: "bf16"
    outcome: positive
    metric: "val_loss"
    delta: "Piecewise quadratic positive branch and trainable ELU-like negative branch matched or outperformed SwiGLU and GELU while using trainable per-layer curvature parameters"
    notes: "Softplus reparameterization ensures positive branch coefficients stay non-negative during gradient updates."
    source_url: "https://arxiv.org/abs/2411.13010"
    locator: "Sections 3-5"
  - source_label: "Apertus Technical Report (8B & 70B Production Adoption)"
    date: "2025-09"
    scale:
      params_total: "8B and 70B dense"
      precision: "bf16"
    outcome: positive
    metric: "production_adoption"
    delta: "Production-adopted in compliant open-weight Apertus 8B and 70B pre-training runs with learnable per-layer activation shaping"
    notes: "Demonstrates xIELU transfers beyond small ablation proxies to 70B-scale dense LLM pre-training."
    source_url: "https://arxiv.org/abs/2509.14233"
    locator: "Architecture section"
assumptions:
  relies_on:
    - "Layer depth benefits from heterogeneous non-linearity profiles rather than one fixed activation across all layers."
    - "Custom fused Triton/CUDA kernels are available to avoid materializing piecewise intermediate buffers."
  why_it_stalled: "Limited ecosystem default support compared to SwiGLU; unfused PyTorch implementations incur memory-bandwidth overhead that can erode FLOP efficiency gains."
sources:
  - title: "Deriving Activation Functions Using Integration"
    url: "https://arxiv.org/abs/2411.13010"
    kind: paper
  - title: "Apertus: Democratizing Open and Compliant LLMs for Global Language Environments"
    url: "https://arxiv.org/abs/2509.14233"
    kind: paper
---

## Problem & Motivation

Standard Transformer FFNs apply an identical, static non-linearity (`GELU`, `SiLU`, `ReLU²`) at every depth of the network. Early layers often act as sharp local feature detectors, whereas middle and late layers perform softer routing and semantic composition. While gated activations (`swiglu-and-gated-ffns`) add multiplicative flexibility, they require a three-matrix FFN projection (`W_gate`, `W_up`, `W_down`) and lock the underlying elementwise shape across all layers.

`xIELU` (Expanded Integral of ELU) derives a smooth, piecewise-differentiable activation function by specifying desirable derivative behavior first and integrating it. This yields a quadratic positive regime (resembling `relu-squared-activation` in curvature and selectivity) combined with a bounded, trainable ELU-like negative branch, controlled by learnable per-layer scalars.

## Mechanism & Clean-Room Architecture

Rather than tuning a hand-crafted scalar curve, xIELU defines the activation piecewise with trainable positive and negative scale parameters `alpha_p` and `alpha_n` (reparameterized through `softplus` so they remain strictly positive) plus a small fixed linear slope floor `beta`:

- **Positive branch (`x > 0`):** `alpha_p * x^2 + beta * x`
- **Negative branch (`x <= 0`):** `alpha_n * (exp(x) - 1) - alpha_n * x + beta * x`

Because `alpha_p` and `alpha_n` are initialized per layer and updated by backpropagation, the network can smoothly interpolate between nearly linear, ReLU-like, ELU-like, and quadratic behaviors at each layer independently. The linear term `beta * x` preserves non-zero gradient flow across the origin, while the `exp(x) - 1 - x` negative term vanishes to second order at `x = 0` so the function and its first derivative remain continuous at the boundary.

When used in place of a gated activation or inside a 2-matrix or gated FFN, only two scalar parameters per layer are added—negligible parameter count—while granting depth-adaptive expressiveness.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class xIELU(nn.Module):
    """Clean-room per-layer trainable xIELU activation."""

    def __init__(
        self,
        alpha_p_init: float = 0.8,
        alpha_n_init: float = 0.8,
        beta: float = 0.5,
    ):
        super().__init__()
        # Invert softplus so softplus(raw) == init at step 0
        self.raw_alpha_p = nn.Parameter(torch.tensor(self._inv_softplus(alpha_p_init)))
        self.raw_alpha_n = nn.Parameter(torch.tensor(self._inv_softplus(alpha_n_init)))
        self.beta = beta

    @staticmethod
    def _inv_softplus(y: float) -> float:
        return float(torch.log(torch.expm1(torch.tensor(y))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha_p = F.softplus(self.raw_alpha_p)
        alpha_n = F.softplus(self.raw_alpha_n)
        pos = x * (self.beta + alpha_p * x)
        # Clamp to 0.0 across the full expm1(xn) - xn branch to preserve C^1 continuity at x = 0
        # while preventing exp(x) overflow on the inactive positive branch.
        xn = torch.minimum(x, x.new_zeros(()))
        neg = (torch.expm1(xn) - xn) * alpha_n + self.beta * x
        return torch.where(x > 0, pos, neg)
```

*(Note: in production training, replace the eager `torch.where` sequence with a fused CUDA/Triton kernel to avoid writing both branches to HBM.)*

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Weight decay silently collapses `raw_alpha_*`:** Always exclude activation scalar parameters (`raw_alpha_p`, `raw_alpha_n`) from decoupled weight decay. Leaving them in the decayed parameter group pushes `softplus(raw) -> ln(2)`, distorting the learned curvature.
- **Unfused eager fallback kills throughput:** Computing `expm1`, quadratic scaling, and `torch.where` as separate PyTorch ops launches 5–7 memory-bound kernels per FFN layer. Without a fused Triton/CUDA kernel, xIELU will trail fused SwiGLU/ReLU² in tokens/sec despite matching or fewer FLOPs.
- **FP32 accumulation for `expm1` and `raw_alpha_*`:** Keep the two scalar parameters in FP32 and clamp the negative-branch argument `xn = torch.minimum(x, 0.0)` before both `expm1(xn)` and `- xn` so large positive `x` never produces `exp(x) = inf` inside the masked-out `neg` tensor (which causes `NaN` in backward gradients due to `0 * inf = NaN`). Do **not** clamp to `-1e-6` only inside `expm1`, as that breaks both value and derivative (`C^1`) continuity at `x = 0`.
- **Optimizer pairing:** Trainable per-layer scalars behave like 1D norm gains—place them in the AdamW parameter group (even when using Muon for 2D matrices).

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `alpha_p_init` | `0.8` | `0.5 – 1.2` | Initial quadratic curvature for positive activations |
| `alpha_n_init` | `0.8` | `0.5 – 1.2` | Initial ELU-like negative branch strength |
| `beta` | `0.5` | `0.2 – 0.8` (fixed) | Baseline linear slope ensuring smooth gradient flow at `x = 0` |
| `weight_decay` on `alpha_*` | `0.0` | Strictly exclude | Prevents decay pulling coefficients toward `softplus(0)` |
| `param_dtype` | `fp32` | Keep in FP32 master | Prevents precision stalling on tiny scalar updates |

## 100-Step Smoke Test

1. Confirm `raw_alpha_p.grad` and `raw_alpha_n.grad` are non-zero, finite, and distinct across layers on step 1.
2. Check zero `NaN`/`Inf` gradients when passing extreme synthetic inputs (`x = torch.tensor([-50.0, 0.0, 50.0])`)—verifying the inactive `neg` branch does not leak `0 * inf` into backward.
3. Log effective `softplus(raw_alpha_p)` and `softplus(raw_alpha_n)` per layer after 100 steps; verify smooth gradual drift (not pinned to `0` or diverging above `5.0`).
4. Benchmark step time against your baseline SwiGLU/GELU FFN: if >8% slower, fuse the forward/backward kernel before scaling up.

## When NOT to Use

- **No fused kernel budget:** On speedrun or short prototyping runs without custom Triton/CUDA kernels, eager xIELU's HBM overhead negates its per-FLOP benefits compared to compiled `swiglu-and-gated-ffns` or `relu-squared-activation`.
- **Strict downstream framework compatibility:** If you need zero-custom-op export to legacy inference engines that only hardcode SwiGLU/GELU, xIELU requires kernel/runtime plugin support.
- **FP8/FP4 runs without activation outlier monitoring:** Quadratic positive branches (`x^2`) amplify upper-tail activation magnitudes faster than linear-asymptote activations; validate dynamic range and scaling factors before launching low-bit runs.
