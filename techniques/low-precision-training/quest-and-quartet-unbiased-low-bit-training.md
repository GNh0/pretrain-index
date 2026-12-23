---
id: quest-and-quartet-unbiased-low-bit-training
name: "Hadamard + Unbiased Gradient Estimators for 1-Bit–4-Bit Training (QuEST, Quartet & Quartet II)"
hardware_backends: [cuda-hopper-blackwell]
category: low-precision-training
modalities:
  - text
  - multimodal
era: 2025
summary: "Pushes sub-8-bit training past naive STE and standard stochastic rounding by combining Hadamard rotation with error-minimizing, unbiased gradient estimators: QuEST pairs Hadamard normalization, MSE-optimal fitting, and Trust Gradient Estimation for 1-4 bit training, while Quartet and Quartet II introduce NVFP4 scaling laws and MS-EDEN (>2x lower quantization error than SR) for end-to-end unbiased FP4 pre-training."
optimizes:
  - compute-efficiency
  - systems-throughput
evidence_tier: T2_single_ablation
aliases:
  - QuEST
  - Quartet
  - Quartet II
  - MS-EDEN
  - Trust Gradient Estimator
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: untested-at-scale
trades_off:
  - stability
blast_radius: distributed-kernel
symptoms_addressed:
  - fp8-fp4-underflow-nan
  - slow-convergence
  - low-mfu
edges:
  requires:
    - fp32-precision-islands-and-wd-masks
  synergizes_with:
    - nvfp4-fp4-pretraining
    - bitnet-158-qat-from-scratch
    - precision-aware-scaling-laws
  conflicts_with: []
  evolved_from:
    - bitnet-158-qat-from-scratch
observations:
  - source_label: "QuEST (2025)"
    date: "2025-02"
    scale:
      precision: "1-bit to 4-bit weights & activations"
    outcome: positive
    metric: "stability_and_pareto_efficiency"
    delta: "Achieved stable training of LLMs down to 1-bit weights and activations with strong accuracy-efficiency Pareto scaling using Hadamard normalization, MSE-optimal fitting, and Trust Gradient Estimator"
    notes: "Addresses clipping/gradient bias in extreme low-bit quantization where standard STE fails silently."
    source_url: "https://arxiv.org/abs/2502.05003"
    locator: "Abstract & Method (QuEST)"
  - source_label: "Quartet (NeurIPS 2025)"
    date: "2025-05"
    scale:
      precision: "Native FP4 (MXFP4 / NVFP4)"
    outcome: positive
    metric: "end_to_end_fp4_optimality_and_speedup"
    delta: "Introduced low-precision scaling laws showing native FP4 training can be compute-optimal for LLMs and achieved major Blackwell FP4 speedups"
    notes: "Uses Hadamard-rotated forward/backward quantization with unbiased stochastic rounding (EDEN) in backward to remove systematic gradient bias."
    source_url: "https://arxiv.org/abs/2505.14669"
    locator: "Abstract & Experiments"
  - source_label: "Quartet II (2026)"
    date: "2026-01"
    scale:
      precision: "NVFP4"
      hardware: "Blackwell (SM 10.0 / SM 12.0)"
    outcome: positive
    metric: "quantization_error_and_speedup"
    delta: "MS-EDEN achieved >2x lower quantization error than standard stochastic rounding and up to 4.2x Blackwell speedup over BF16 in NVFP4 LLM pre-training"
    notes: "Improves unbiased gradient estimation specifically for NVFP4's micro-block E2M1 + E4M3 scale layout."
    source_url: "https://arxiv.org/abs/2601.22813"
    locator: "Abstract & MS-EDEN Estimator / Blackwell Benchmarks"
assumptions:
  relies_on:
    - "Fast fused Walsh-Hadamard transform (FWHT) kernels paired with block-quantized FP4/INT Tensor Cores (e.g., Blackwell SM 10.0 / SM 12.0a)"
    - "Careful separation of forward MSE-optimal quantization from backward unbiased quantization"
  why_it_stalled: "Requires cutting-edge custom CUDA kernels (SM 10.0/12.0a) not yet standardized across general training frameworks, and faces bias-vs-variance trade-offs below 4 bits when scaling to multi-trillion-token frontier horizons."
sources:
  - title: "QuEST: Stable Training of LLMs with 1-Bit Weights and Activations"
    url: "https://arxiv.org/abs/2502.05003"
    kind: paper
  - title: "Quartet: Native FP4 Training Can Be Optimal for Large Language Models"
    url: "https://arxiv.org/abs/2505.14669"
    kind: paper
  - title: "Quartet II: Accurate LLM Pre-Training in NVFP4 by Improved Unbiased Gradient Estimation"
    url: "https://arxiv.org/abs/2601.22813"
    kind: paper
---

## Problem & Motivation

When pushing pre-training precision down to `4-bit` (`NVFP4` / `MXFP4`) or `1–2 bit` weights and activations, standard recipes break down for two distinct reasons:
1. **Heavy-tailed outlier distortion**: Narrow grids (like FP4 `E2M1`, which has only 8 non-negative magnitudes `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`) collapse catastrophically when a single channel exceeds the median by `10×–100×`.
2. **Gradient estimator bias vs. variance**: Naive Straight-Through Estimation (`STE`) clips and biases gradients downward/upward around saturation boundaries; meanwhile, naive **stochastic rounding** (`SR`) removes bias at the cost of massive gradient variance (which slows convergence unless compensated by more tokens or larger width).

**QuEST** (1–4 bit) and **Quartet / Quartet II** (native FP4 / NVFP4) attack both bottlenecks simultaneously by applying **orthogonal Hadamard rotation** (flattening outliers into near-Gaussian blocks) paired with **specialized error-minimizing gradient estimators**.

## Mechanism & Clean-Room Architecture

The shared mathematical pipeline across QuEST, Quartet, and Quartet II combines three stages per linear layer:
1. **Hadamard Rotation (`H`)**: Multiply inputs/weights/gradients along the reduction dimension in blocks (e.g., `B = 128` or `B = 16/32`) by an orthogonal normalized Walsh-Hadamard matrix (`H^T H = I`). Because `H` is orthogonal, `(X H)(W H)^T = X W^T` exactly in full precision—while outlier spikes are smeared uniformly into well-behaved Gaussian coordinates ideal for FP4 or 1–2 bit grids.
2. **Forward MSE-Optimal Quantization (QuEST / Quartet)**: Fit the block scale to minimize expected `L2` quantization error (rather than blindly setting `scale = amax / qmax`, which over-allocates dynamic range to rare tail points).
3. **Unbiased / Trust Backward Estimation**:
   - **QuEST (Trust Gradient Estimator)**: Masks/trusts STE gradients primarily inside the non-extreme reliable region to prevent wildly erroneous updates on severely clipped entries while keeping learning stable down to 1-bit weights and activations.
   - **Quartet / Quartet II (EDEN / MS-EDEN)**: Uses **round-to-nearest (RTN)** to find the low-variance quantized grid point and then applies a **single scalar unbiased correction / stochastic rounding factor** across the block—preserving unbiasedness (`E[q(g)] = g`) with dramatically lower variance (`>2×` lower quantization error in MS-EDEN vs standard elementwise SR).

```python
import torch

def fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Clean-room normalized Fast Walsh-Hadamard Transform along last dim (power of 2)."""
    h = 1
    y = x.clone()
    d = y.shape[-1]
    while h < d:
        y = y.view(*y.shape[:-1], d // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).view_as(x)
        h *= 2
    return y / (d ** 0.5)

def eden_quantize_with_rht(x: torch.Tensor, qmax: int = 3, eps: float = 1e-12) -> torch.Tensor:
    """Clean-room EDEN-style quantization using randomized Hadamard rotation + reciprocal scale.

    Applies randomized sign flips + FWHT (R = H @ D), round-to-nearest quantization to a
    symmetric integer grid, and the EDEN reciprocal scale s = ||x_rot||^2 / <x_rot, q_rtn>
    (so <x_rot, s * q_rtn> == ||x_rot||^2 exactly). Exact unbiasedness holds under isotropic
    random rotation (and closely under RHT on multi-level grids such as FP4 E2M1); Quartet II
    (MS-EDEN) refines this further by shifting stochastic rounding onto the microscale factors.
    """
    signs = torch.randint(0, 2, x.shape, device=x.device, dtype=x.dtype) * 2 - 1
    x_rot = fwht_last_dim(x * signs)
    # Symmetric RTN grid (stand-in for FP4 E2M1 quantization)
    grid_scale = x_rot.abs().amax(dim=-1, keepdim=True).clamp(min=eps) / float(qmax)
    q_rtn = (x_rot / grid_scale).round().clamp(-qmax, qmax) * grid_scale
    # True EDEN reciprocal scale factor (unlike biased LS projection <x, q> / ||q||^2)
    num = (x_rot * x_rot).sum(dim=-1, keepdim=True)
    denom = (x_rot * q_rtn).sum(dim=-1, keepdim=True).clamp(min=eps)
    eden_scale = num / denom
    # Rotate back via inverse R^T = D @ H
    return fwht_last_dim(eden_scale * q_rtn) * signs
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Hadamard block overhead kills naive implementations**: Calling Hadamard transforms as separate PyTorch kernels writes full tensors to HBM and destroys FP4 Tensor Core gains. Production speedups (`up to 4.2×` in Quartet II) require **fusing** `FWHT + block quantization` into a single CUDA kernel (`sm100`/`sm120a`).
- **Random sign flips across steps vs fixed signs**: Using a fixed randomized diagonal sign vector `D` (`H D`) breaks alignment with axis-aligned outlier channels; forgetting to match `D` consistently between forward `X` and weight `W` (or `Dgrad`/`Wgrad` transpose paths) silently corrupts matrix multiplies.
- **Unbiasedness only works on the *backward* path (don't confuse fwd vs bwd)**: Forward passes usually favor lower-MSE deterministic RTN (or Quartet's optimal forward scale), while backward gradient paths demand unbiased estimators (EDEN/MS-EDEN) to prevent systematic gradient drift over tens of thousands of steps.
- **Loss comparisons require Compute-Optimal IsoFLOP framing**: Native FP4 always has slightly higher loss *per token* than BF16; Quartet's claim is that once you factor in `~3–4×` throughput gains on Blackwell, FP4 wins on **loss per FLOP / wall-clock second**—evaluate on tokens-per-second *and* final loss, not tokens alone.

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `hadamard_block_size` | `128` (or `16`/`32` matching FP4 micro-block) | Must be a power of 2; larger blocks smear outliers better |
| `fwd_quant_objective` | `MSE-optimal` | Slightly shrinks scale vs raw `amax` to lower average distortion |
| `bwd_estimator` | `MS-EDEN` (NVFP4) / `Trust` (1–2 bit) | Avoid naive elementwise SR when MS-EDEN kernels are available |
| `target_precision` | `NVFP4 (E2M1)` or `1-bit–4-bit` | `1-bit` requires careful QuEST scaling; `4-bit` closer to BF16 parity |
| `high_prec_islands` | Embeddings, `lm_head`, norms, attention softmax | Never apply 1–4 bit Hadamard quantization to routers/norms |

## 100-Step Smoke Test

- Verify **exact orthogonality** unit test: `fwht_last_dim(fwht_last_dim(x))` matches `x` to `< 1e-5` in FP32.
- Verify **unbiasedness** unit test on your backward quantizer: average `q_bwd(g)` over 1,000 random draws on a fixed vector `g` and confirm `|mean(q_bwd(g)) - g| / |g| -> 0`, while checking empirical variance beats naive elementwise SR.
- Run a 200-step A/B against BF16 and standard RTN-FP4: confirm Quartet/QuEST strictly lowers training loss gap vs RTN-FP4 with no divergence.

## When NOT to Use

- On Hopper (`SM 9.0`) or older GPUs lacking native FP4 Tensor Cores—emulated FP4 provides zero training speedup over FP8/BF16.
- For quick prototyping without custom CUDA kernel support (`sm100`/`sm120a`), where `mxfp8-microscaling-pretraining` is far simpler and production-hardened.
- At `> 100B` frontier scale without running a dedicated long-horizon stability check first, since Quartet/QuEST remain relatively recent (`2025–2026`) compared to FP8 recipes.
