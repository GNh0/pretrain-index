---
id: u-mup-unit-scaled-parametrization
name: "u-muP (Unit-Scaled Maximal Update Parametrization)"
category: initialization-parametrization
modalities:
  - text
  - modality-agnostic
era: 2024
summary: "Unifies Unit Scaling (keeping activations, weights, and gradients near unit variance ~1 across every op) with Maximal Update Parametrization (muP) width-scaling transfer, delivering zero-shot hyperparameter transfer AND native FP8-ready dynamic ranges out of the box."
optimizes:
  - stability
  - compute-efficiency
  - sample-efficiency
evidence_tier: T2_single_ablation
aliases:
  - u-muP
  - "u-μP"
  - Unit-Scaled muP
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
step_overhead: low
blast_radius: local-module
symptoms_addressed:
  - hp-transfer-failure
  - fp8-fp4-underflow-nan
  - loss-spike
  - grad-norm-explosion
edges:
  requires: []
  synergizes_with:
    - fp8-blockwise-training
    - unit-scaling-low-precision
    - adamw-decoupled
  conflicts_with: []
  evolved_from:
    - mup-and-completep
    - unit-scaling-low-precision
observations:
  - source_label: "u-muP: The Unit-Scaled Maximal Update Parametrization (Blake et al., Graphcore, 2024)"
    date: "2024-07"
    scale:
      params_total: "Transformer LMs (width sweeps up to multi-billion scale)"
      precision: "bf16/fp8"
    outcome: positive
    metric: "hp_transfer_and_fp8_readiness"
    delta: "Preserved muP's zero-shot hyperparameter transfer across width while fixing default activation/gradient scales to ~1.0 so FP8 pre-training runs cleanly without extensive per-tensor scaling tuning"
    notes: "Replaces arbitrary magic constants (e.g. init std=0.02, loss scaling) with analytical unit-variance scaling factors derived from operator fan-in and residual algebra."
    source_url: "https://arxiv.org/abs/2407.17465"
    locator: "Sections 2-5"
assumptions:
  relies_on:
    - "Every op (matmul, softmax, SwiGLU, residual add, cross-entropy) propagates unit variance in both forward activations and backward gradients at initialization."
    - "Scaling constants are applied uniformly across the entire network—mixing unscaled PyTorch defaults breaks the invariant."
  why_it_stalled: "Adoption requires refactoring core Transformer ops (especially attention softmax, SwiGLU, residual additions, and output projections) to carry analytical scale factors rather than dropping into vanilla nn.Linear defaults."
sources:
  - title: "u-μP: The Unit-Scaled Maximal Update Parametrization"
    url: "https://arxiv.org/abs/2407.17465"
    kind: paper
---

## Problem & Motivation

Standard `mup-and-completep` solves **width-scaling hyperparameter transfer** by prescribing relative scaling rules (`width_mult = d / d_base`), yet it still leaves the *base* model dependent on arbitrary unscaled constants (`std = 0.02`, unscaled residual additions, drifting attention/FFN variance). Those unscaled base magnitudes often sit far outside FP8's narrow E4M3/E5M2 dynamic range—forcing fragile manual loss/activation scaling sweeps before every low-bit run!

**u-μP** unifies Graphcore's **Unit Scaling** (`unit-scaling-low-precision`) with **μP**: every weight, activation, and gradient is analytically scaled to variance `~1.0` at step 0 *and* stays width-transferable across orders of magnitude in model size.

## Mechanism & Clean-Room Architecture

u-μP replaces arbitrary initialization stds and unscaled ops with **analytical scale multipliers** derived from three rules:

1. **Unit-variance linear layers (`s = 1 / sqrt(fan_in)`):** Initialize weights `W ~ N(0, 1)` (or unit-variance uniform) and multiply the output by `1 / sqrt(d_in)` (or scaled appropriately with `muP` width multipliers for `output` / `input` projections, pairing with decoupled `weight_decay` and `lr` rules!).
2. **Unit-preserving residual additions:** When combining a skip connection `x` with a sub-layer delta `f(x)` across `L` blocks (each of variance `1`), weight the residual accumulation so total variance stays `~1.0` (e.g., `tau`-weighted running interpolation `sqrt(1 - tau) * x + sqrt(tau) * f(x)` with `tau ≈ 1 / L` or explicit fixed `1 / sqrt(2 * L)` branch scaling).
3. **Unit-preserving non-linearities & attention:** Scale `SiLU(x)`, `SwiGLU`, `RMSNorm`, and `softmax` inputs/outputs by analytically computed scalar constants so neither forward values nor backward gradients shrink/explode (e.g., `SiLU(x) / c_silu`, `1 / sqrt(d_head)` attention scores, `alpha_attn` output scale).
4. **Decoupled μP LR scaling + independent WD:** Combine with `AdamW` per-tensor learning rates scaled strictly by μP width rules (`eta_hidden ∝ 1 / sqrt(d_in)` under unit-scaled weights or absorbed into the `scale_mult` rule depending on parameterization convention), ensuring the **exact same global LR hyperparameter** optimizes both a `100M` proxy and a `10B+` target cleanly!

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class UnitScaledLinear(nn.Module):
    """Unit-scaled linear layer with explicit forward/backward scale constant.

    Keeps stored weights at O(1) variance (FP8-friendly!) while preserving
    unit-variance activations and muP-compatible width transfer.
    """

    def __init__(self, d_in: int, d_out: int, mult: float = 1.0):
        super().__init__()
        self.d_in = d_in
        self.scale = (mult / math.sqrt(d_in))
        self.weight = nn.Parameter(torch.randn(d_out, d_in))  # unit std!

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight) * self.scale


class UnitScaledResidualAdd(nn.Module):
    """Variance-preserving residual blend keeping stream std ~ 1.0 across depth."""

    def __init__(self, n_layers: int):
        super().__init__()
        # Equal-weight scaling across 2*L sub-layers (or use tau-weighted recurrence)
        tau = 1.0 / (2.0 * max(1, n_layers))
        self.skip_scale = math.sqrt(1.0 - tau)
        self.branch_scale = math.sqrt(tau)

    def forward(self, x: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
        return x * self.skip_scale + branch * self.branch_scale


def unit_scaled_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    # Analytical empirical normalization constant keeping E[(silu(g)*u)^2] ~ 1 for g,u ~ N(0,1)
    # Exact constants in u-muP paper account for both forward and backward variance balance.
    return (F.silu(gate) * up) * (1.0 / 0.596)
```

*(Note: verify exact analytical forward/backward constants from the `unit-scaling` / `u-muP` library if using custom activations or non-default variance rules, especially for the backward pass scaling factors!)*

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Mixing even ONE unscaled PyTorch module breaks everything:** Drop-in replacing just `nn.Linear` while leaving an unscaled residual `+` or unscaled `SiLU` causes variance to drift exponentially across 40+ layers. Audit *every* op from token embedding through cross-entropy.
- **Weight storage variance vs optimizer LR rules:** Because `UnitScaledLinear` stores `W` at std `~1.0` (instead of `~1 / sqrt(d_in)`), standard AdamW LR (`3e-4`) would update `W` by `3e-4` relative to `1.0` instead of `0.02`—which is *50× smaller relative step size* unless you apply the paper's exact per-layer μP/unit-scaling LR formula!
- **FP8 benefits require checking backward grad scales too:** Unit-scaling keeps forward activations near `1.0`, **and** backward gradients near `1.0` (using custom `ScaleBwd` / unit-scaling autograd functions where forward and backward gain constants differ, such as `softmax` and `SwiGLU`).
- **Tied embeddings:** Be careful when tying `wte` and `lm_head`—`u-μP` prescribes distinct forward/logit scaling multipliers so output logits stay `O(1)` at initialization while embedding lookups stay unit-variance.

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `weight_init_std` | `1.0` | Explicit `mult / sqrt(d_in)` on output | FP8-friendly unit weight magnitude |
| `residual_tau` | `1 / (2 * L)` | Or tuned fixed blend | Keeps residual variance `~1.0` across depth |
| `global_lr` | Tune once on proxy | Transfers via μP width rules | Zero-shot scale transfer |
| `wd_mode` | Independent WD (`lr * wd`) | Match `mup-and-completep` | Prevents width-coupled shrinkage drift |

## 100-Step Smoke Test

1. **Variance audit (mandatory!):** On step 0 (single forward+backward batch), print `std()` of every layer's input, attention output, FFN output, residual stream, and **every weight's `.grad` tensor**: all should lie tightly around `0.3 – 3.0` (NOT `1e-4` or `1e+3`!).
2. Run a tiny **width sweep** (e.g., `d = 256, 512, 1024`) over 5 LR values: confirm the optimal LR curve aligns at the **exact same peak LR** across all three widths.
3. Verify initial loss at step 0 is close to `log(vocab_size)` (proving `lm_head` logit scale is properly unit-balanced).

## When NOT to Use

- **Converting existing pretrained checkpoints:** u-μP is a from-scratch parameterization; folding its scale factors into legacy checkpoints requires careful weight re-scaling.
- **If you want zero architectural refactor for a single one-off run:** Standard `pre-ln-rmsnorm` + `qk-norm` + `fp8-blockwise-training` already handles FP8 comfortably via blockwise scaling without refactoring every op's variance constants.
