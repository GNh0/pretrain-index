---
id: coat-fp8-optimizer-activation-compression
name: "COAT: FP8 Optimizer States & Mixed-Granularity Activation Compression"
hardware_backends: [cuda-hopper-blackwell]
category: low-precision-training
modalities:
  - text
  - vision
  - multimodal
era: 2024
summary: "Compresses both Adam optimizer states and saved activations into FP8 using Dynamic Range Expansion for narrow optimizer-moment distributions and mixed-granularity activation quantization (per-tensor for linear GEMMs, per-group for non-linear ops). Cuts end-to-end training memory by ~1.54x and speeds up training ~1.43x versus BF16."
optimizes:
  - systems-throughput
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - COAT
  - FP8 Optimizer States
  - Dynamic Range Expansion
  - Mixed-Granularity Activation FP8
scale_regimes:
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - stability
blast_radius: optimizer-loop
symptoms_addressed:
  - oom-activation-memory
  - low-mfu
  - fp8-fp4-underflow-nan
edges:
  requires: []
  synergizes_with:
    - smooth-swiglu-fp8-outlier-mitigation
    - selective-activation-checkpointing
  conflicts_with:
    - quantized-optimizer-states-8bit
  evolved_from:
    - quantized-optimizer-states-8bit
    - fp8-delayed-vs-current-scaling-recipes
observations:
  - source_label: "COAT (ICLR 2025)"
    date: "2024-10"
    scale:
      precision: "FP8 (weights/acts/optimizer states)"
      hardware: "Hopper FP8 GPUs"
    outcome: positive
    metric: "end_to_end_memory_and_speed_vs_bf16"
    delta: "~1.54x end-to-end memory reduction and ~1.43x training speedup versus BF16 with nearly lossless accuracy"
    notes: "Combines Dynamic Range Expansion (power-law transform before FP8 quantization of Adam m_t and v_t moments) with mixed-granularity activation quantization (per-tensor for linear layers, fine-grained per-group for non-linear layers)."
    source_url: "https://arxiv.org/abs/2410.19313"
    locator: "Abstract & Experiments"
  - source_label: "NVlabs/COAT Official Code"
    date: "2025"
    scale:
      precision: "FP8"
    outcome: positive
    metric: "open_source_implementation"
    delta: "Provides Triton/CUDA kernels for FP8 AdamW with Dynamic Range Expansion and mixed-granularity activation saving"
    notes: "Built to complement FP8 Tensor Core GEMM engines by attacking the non-GEMM memory bottlenecks left untouched by standard FP8 linear layers."
    source_url: "https://github.com/NVlabs/COAT"
    locator: "Repository README"
assumptions:
  relies_on:
    - "Adam/AdamW optimizer where first (m_t) and second (v_t) moments dominate HBM capacity alongside saved activations"
    - "Per-group scaling support for non-linear layer activations (LayerNorm, SiLU/SwiGLU, softmax)"
    - "Careful dynamic-range alignment on Adam's strictly positive second moment v_t"
  why_it_stalled: "Custom kernel maintenance burden and heightened sensitivity of Adam's v_t moment under long trillion-token runs (where FP8 rounding in v_t can amplify small-denominator instability); competing approaches keep v_t in BF16/FP32 while compressing activations via MXFP8 or selective checkpointing."
sources:
  - title: "COAT: Compressing Optimizer states and Activation for Memory-Efficient FP8 Training"
    url: "https://arxiv.org/abs/2410.19313"
    kind: paper
  - title: "NVlabs/COAT"
    url: "https://github.com/NVlabs/COAT"
    kind: repository
---

## Problem & Motivation

Standard FP8 training recipes (such as Transformer Engine `DelayedScaling` or `Float8CurrentScaling`) quantize matrix-multiplication operands, leaving two massive HBM consumers uncompressed:
1. **Optimizer states**: FP32 AdamW `m_t` and `v_t` buffers consume 8 bytes/param (often 12–16 bytes/param including master weights).
2. **Non-linear activations**: Outputs saved for backward passes of LayerNorm/RMSNorm, SwiGLU, and residual operations are often left in BF16 because coarse per-tensor FP8 destroys their skewed distributions.

Naive quantization of Adam moments directly to FP8 fails because `m_t` and especially `v_t` span many orders of magnitude with tightly clustered values that underutilize FP8's non-uniform exponent/mantissa grid. **COAT** unlocks full-stack FP8 memory efficiency by matching quantization math to each tensor's distribution.

## Mechanism & Clean-Room Architecture

COAT introduces two complementary mechanisms:
1. **Dynamic Range Expansion (DRE) for Optimizer States**: Before quantizing optimizer state `s` (Adam `m_t` or `v_t`) into FP8 per group, apply a signed power-law expansion `f(s) = sign(s) * |s|^k` (with hyperparameter `k`, calibrated per moment type to spread clustered magnitudes evenly across FP8 exponent bins), then quantize with per-group scaling. When reading states back during `adamw.step()`, apply the exact inverse `f^{-1}(q) = sign(q) * |q|^{1/k}` inside the fused Triton/CUDA optimizer kernel so extra FP32 materialization never touches HBM.
2. **Mixed-Granularity Activation Quantization**: Save linear-layer inputs in **per-tensor FP8** (aligned directly with FP8 Tensor Core GEMMs, avoiding extra requantization), while saving non-linear layer activations (LayerNorm, activations, gated products) in **fine-grained per-group FP8** (`1×G` group scaling) to preserve heavy-tailed channels without degrading gradients.

```python
import torch

def dre_quantize_fp8(
    state: torch.Tensor,
    k: float = 0.5,
    group_size: int = 128,
    fp8_max: float = 448.0,
    dtype=torch.float8_e4m3fn,
):
    """Clean-room Dynamic Range Expansion (DRE) for Adam moments."""
    orig_shape = state.shape
    flat = state.float().reshape(-1, group_size)
    # Expand clustered magnitudes across FP8 exponent grid
    expanded = flat.sign() * flat.abs().clamp(min=1e-30).pow(k)
    amax = expanded.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / fp8_max
    q = (expanded / scale).clamp(-fp8_max, fp8_max).to(dtype)
    return q.reshape(orig_shape), scale.squeeze(-1), orig_shape

def dre_dequantize_fp8(
    q: torch.Tensor, scale: torch.Tensor, k: float = 0.5, group_size: int = 128
) -> torch.Tensor:
    expanded = q.float().reshape(-1, group_size) * scale.unsqueeze(-1)
    return (expanded.sign() * expanded.abs().pow(1.0 / k)).reshape(q.shape)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Adam `v_t` is far more fragile than `m_t`**: Small rounding or underflow errors in `v_t` sit inside the denominator `1 / (sqrt(v_t) + eps)` and directly explode effective step sizes on rare/low-gradient parameters (echoed independently in `smooth-swiglu-fp8-outlier-mitigation`). If you see late-stage spikes, keep `v_t` in BF16/FP32 (or lower `k` / use `E5M2` with smaller group size) before abandoning FP8 `m_t`.
- **Zero-value clamping inside `pow(k)`**: Because the derivative of `x^k` for `0 < k < 1` diverges at `0`, always handle `state == 0` explicitly inside the fused kernel (`sign(0) = 0`) and guard `clamp(min=eps)` against NaN/Inf.
- **Overhead of `pow(k)` in Python**: The pseudocode above is illustrative only; without fusing DRE + quantization into the AdamW Triton/CUDA kernel, HBM traffic for `expanded` negates both the memory and speed wins.
- **Re-quantization boundary mismatch**: Ensure non-linear ops producing inputs directly consumed by FP8 GEMMs don't double-quantize unnecessarily—keep per-tensor views for linear inputs and per-group views strictly for activation-only backward dependencies.

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `optimizer_state_dtype` | `E4M3` (with DRE) | Use `E5M2` or BF16 fallback for `v_t` if long-horizon spikes occur |
| `dre_exponent_k` | Tuned per moment (`m_t`, `v_t`) | Typically `0 < k < 1` to flatten dynamic range (e.g., `0.25–0.75`) |
| `opt_group_size` | `128` | Smaller groups (`32–64`) raise accuracy at higher scale metadata cost |
| `act_linear_granularity` | `per-tensor` | Matches Hopper FP8 Tensor Core layouts |
| `act_nonlinear_granularity` | `per-group` | Preserves outliers in norms and gated FFNs |

## 100-Step Smoke Test

- Verify peak GPU HBM drops meaningfully (~30–40% for optimizer + activations depending on batch/context size) relative to BF16.
- Run a 200-step A/B against FP32-AdamW + BF16 activations: inspect both loss delta (`< 0.3%` relative) and the per-layer ratio `||m_t / (sqrt(v_t) + eps)||` to ensure small-gradient parameters (biases, norms, rare embeddings) aren't experiencing inflated updates from `v_t` underflow.

## When NOT to Use

- On multi-trillion-token frontier runs where you already have ample FSDP-sharded HBM across hundreds of GPUs—stability risk in FP8 `v_t` rarely justifies saving 2–4 bytes/param compared to BF16 optimizer states.
- If using non-Adam optimizers (`Muon`, `Lion`, `Adafactor`) whose state statistics differ substantially from `m_t`/`v_t`.
- If you cannot run custom fused Triton/CUDA optimizer kernels (pure PyTorch falls back to slow FP32 temporaries).
