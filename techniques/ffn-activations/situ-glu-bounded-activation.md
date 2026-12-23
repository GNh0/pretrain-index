---
id: situ-glu-bounded-activation
name: SiTU-GLU (Sigmoid Tanh Unit Bounded Gated Activation)
category: ffn-activations
modalities:
  - text
  - multimodal
era: 2026
summary: "Replaces unbounded SwiGLU with a smoothly bounded gated linear unit using `tanh` soft-caps on both the gate (`beta_1=4`) and up (`beta_2=25`) branches, strictly capping expert FFN activations at `+-100` to prevent low-precision overflow under extreme MoE sparsity."
optimizes:
  - stability
evidence_tier: T3_production_adopted
aliases:
  - SiTU-GLU
  - Sigmoid Tanh Unit GLU
secondary_categories:
  - training-stability
  - low-precision-training
scale_regimes:
  - large
  - frontier
scaling_verdict: large-scale-only
trades_off:
  - systems-throughput
step_overhead: moderate
blast_radius: local-module
symptoms_addressed:
  - fp8-fp4-underflow-nan
  - loss-spike
  - grad-norm-explosion
edges:
  requires: []
  synergizes_with:
    - latent-moe-projected-experts
    - per-head-muon-orthogonalization
    - fp8-blockwise-training
    - pre-ln-rmsnorm
  conflicts_with: []
  evolved_from:
    - swiglu-and-gated-ffns
    - smooth-swiglu-fp8-outlier-mitigation
observations:
  - source_label: "Kimi K3 (Moonshot AI)"
    date: "2026-07"
    scale:
      params_total: "2.8T"
      params_active: "104B"
      seq_len: 1048576
      precision: "bf16/mxfp4-qat"
    outcome: positive
    metric: "activation_stability_under_extreme_sparsity"
    delta: "Strictly bounded MoE intermediate activations via SiTU-GLU (beta_1=4.0, beta_2=25.0, max magnitude 100) paired with pre-up-proj RMSNorm inside 896-expert Stable LatentMoE"
    notes: "Uses MXFP4 weights / MXFP8 activations QAT alongside BF16 master/comm/non-MoE precision; prevents multiplicative SwiGLU outlier spikes from overflowing low-precision microscaled formats during 2.8T training; part of Kimi K3's ~2.5x scaling efficiency gain vs Kimi K2."
    source_url: "https://arxiv.org/abs/2607.24653"
    locator: "Technical Report Overview / Stable LatentMoE"
assumptions:
  relies_on:
    - "Fused elementwise kernel support so the extra tanh evaluations stay memory-bandwidth hidden inside the FFN activation op."
  why_it_stalled: "Standard SwiGLU computes silu(g) * u, which grows quadratically when gate and up pre-activations both spike—causing catastrophic dynamic-range blowups in FP8/FP4 and ultra-sparse MoE experts."
sources:
  - title: "Kimi K3 Technical Report"
    url: "https://arxiv.org/abs/2607.24653"
    kind: report
  - title: "MoonshotAI/Kimi-K3"
    url: "https://github.com/MoonshotAI/Kimi-K3"
    kind: repository
---

## Mechanism

In standard `SwiGLU(g, u) = (g * sigmoid(g)) * u`, both branches grow linearly for positive inputs, so their element-wise product grows **quadratically** during outlier events. Under ultra-sparse MoE routing (hundreds of experts receiving noisy rare tokens) and low-precision training (`FP8` / `MXFP4` / `NVFP4`), those rare multiplicative spikes saturate block scaling factors, inject massive quantization error into neighboring normal channels, and trigger NaN cascades.

**SiTU-GLU (Sigmoid Tanh Unit GLU)** applies separate `tanh` soft-caps to both branches while preserving standard SwiGLU behavior near the origin:

$$
\text{SiTU-GLU}(g, u) = \left[ \beta_1 \tanh\!\left(\frac{g}{\beta_1}\right) \cdot \sigma(g) \right] \odot \left[ \beta_2 \tanh\!\left(\frac{u}{\beta_2}\right) \right]
$$

- Near zero (`|g| << beta_1`, `|u| << beta_2`), `beta * tanh(z / beta) ≈ z`, recovering standard `SwiGLU` gradient flow and expressivity.
- In the tails, `|tanh(.)| <= 1` imposes a **hard, smooth magnitude ceiling**: `|SiTU-GLU(g, u)| <= beta_1 * beta_2`. With Kimi K3's settings (`beta_1 = 4.0`, `beta_2 = 25.0`), every intermediate coordinate is strictly bounded within **`[-100, 100]`**.
- Unlike hard clipping (`clamp`), `tanh` remains infinitely differentiable everywhere (no sudden zero-derivative plateau jump, though gradients smoothly taper in extreme saturation).

## Minimal Clean-Room Pseudocode

```python
import torch

def situ_glu(
    gate: torch.Tensor,
    up: torch.Tensor,
    beta1: float = 4.0,
    beta2: float = 25.0,
) -> torch.Tensor:
    # gate, up: [..., d_ff] — compute in FP32 inside low-precision fused kernels
    g = gate.float()
    u = up.float()
    gated = beta1 * torch.tanh(g / beta1) * torch.sigmoid(g)
    value = beta2 * torch.tanh(u / beta2)
    return (gated * value).to(gate.dtype)
```

## Hyperparameter Knobs & Safe Defaults

- **`beta1` (gate soft-cap):** Default **`4.0`** (asymmetric because `g` multiplies `sigmoid(g)` and saturates cleanly without truncating typical `[-2, +3]` gate dynamics).
- **`beta2` (up/value soft-cap):** Default **`25.0`** (keeps linear dynamic range wide for normal activations while eliminating `>100` outliers).
- **Combined ceiling:** `beta1 * beta2 = 100.0`. Tightening below `~30` risks under-fitting sharp memory lookup experts; loosening beyond `~500` forfeits FP4/FP8 protection.
- **Architectural pairing:** Kimi K3 additionally places `RMSNorm` immediately before the expert up-projections inside `Stable LatentMoE`.

## 100-Step Smoke Test

- Verify maximum absolute output `situ_glu(g, u).abs().max()` never exceeds `beta1 * beta2` even when injecting synthetic `+-1e4` inputs.
- Check fraction of elements saturated (`|g| > 2 * beta1` or `|u| > 2 * beta2`) across the first 100 steps: should remain very small (`<0.5%`). If a large fraction saturates immediately, lower initialization scale or check pre-norm scaling.
- Confirm the fused kernel backward pass matches finite-difference / PyTorch autograd reference in FP32 to `<1e-4` relative error.

## Tradeoffs, Failure Modes & Scale Behavior

- **Extra transcendental ops:** Two `tanh` calls plus one `sigmoid` add ALU work if run unfused in eager PyTorch; always fuse into the Triton/CUDA gated-activation kernel so execution remains HBM-bandwidth bound.
- **Saturation vanishing gradients:** If learning rate or initialization drives pre-activations far past `beta1`/`beta2`, `sech^2` shrinks exponentially and slows expert recovery.
- **When SwiGLU is enough:** At `<1B` BF16 dense scales without extreme MoE sparsity or FP4 quantization, standard `SwiGLU` behaves identically with marginally less kernel math.
