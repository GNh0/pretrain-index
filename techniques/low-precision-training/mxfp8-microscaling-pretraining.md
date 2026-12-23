---
id: mxfp8-microscaling-pretraining
name: "MXFP8 (OCP Microscaling E4M3 + UE8M0) Pre-training Recipes"
hardware_backends: [cuda-hopper-blackwell]
category: low-precision-training
modalities:
  - text
  - vision
  - multimodal
era: 2025
summary: "Quantizes blocks of 32 contiguous elements in E4M3 FP8 paired with a shared power-of-two UE8M0 block scale natively inside Blackwell (SM 10.0+) Tensor Cores, isolating outliers locally without delayed amax_history lag. Requires careful scale conversion/rounding modes to avoid long-horizon divergence across trillion-token runs."
optimizes:
  - systems-throughput
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - MXFP8
  - Microscaling FP8
  - OCP MXFP8
  - E4M3 UE8M0
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: distributed-kernel
symptoms_addressed:
  - fp8-fp4-underflow-nan
  - low-mfu
  - oom-activation-memory
edges:
  requires:
    - fp32-precision-islands-and-wd-masks
  synergizes_with:
    - smooth-swiglu-fp8-outlier-mitigation
    - qk-norm
  conflicts_with:
    - fp8-delayed-vs-current-scaling-recipes
    - int8-switchback-jetfire-training
  evolved_from:
    - fp8-delayed-vs-current-scaling-recipes
    - fp8-blockwise-training
observations:
  - source_label: "NVIDIA Recipes for Pre-training LLMs with MXFP8"
    date: "2025-06"
    scale:
      tokens: "up to 15T"
      precision: "MXFP8 (E4M3 + UE8M0, block 32)"
      hardware: "Blackwell (SM 10.0+)"
    outcome: positive
    metric: "loss_parity_and_convergence_vs_bf16"
    delta: "Matched BF16 pre-training convergence across long-horizon runs up to 15T tokens once scale/rounding conversion modes were fixed"
    notes: "Key finding: default OCP microscaling conversion/rounding settings can cause divergence over long horizons; improved scale conversion (avoiding systematic scale underflow/clipping) restores parity with BF16 without needing delayed amax history."
    source_url: "https://arxiv.org/abs/2506.08027"
    locator: "Abstract & MXFP8 Recipe / Rounding Conversion Ablations"
  - source_label: "NVIDIA TransformerEngine Blackwell MXFP8 Support"
    date: "2025"
    scale:
      precision: "MXFP8"
      hardware: "Blackwell"
    outcome: positive
    metric: "production_recipe_availability"
    delta: "Native MXFP8 block-32 E4M3/UE8M0 scaling integrated into TransformerEngine recipe API alongside DelayedScaling and Float8CurrentScaling"
    notes: "Hardware block-scaled MMA fuses scale application inside Tensor Cores, eliminating the software epilogue/CUDA-core promotion overhead needed by Hopper 1x128/128x128 blockwise FP8."
    source_url: "https://github.com/NVIDIA/TransformerEngine"
    locator: "Repository README & MXFP8 recipe support"
assumptions:
  relies_on:
    - "Blackwell (SM 10.0+) or OCP MX-compliant Tensor Cores supporting native block-32 UE8M0-scaled E4M3 MMA"
    - "Contiguous 32-element alignment along the reduction (K) dimension for both forward and backward layouts"
    - "Improved E8M0 scale rounding/conversion formula to avoid downward bias or clipping on long runs"
  why_it_stalled: "Unavailable natively on Hopper (SM 9.0) hardware; requires dual-layout quantization (rowwise for Fprop/Dgrad and colwise for Wgrad) unless fused efficiently into preceding ops."
sources:
  - title: "Recipes for Pre-training LLMs with MXFP8"
    url: "https://arxiv.org/abs/2506.08027"
    kind: paper
  - title: "NVIDIA/TransformerEngine"
    url: "https://github.com/NVIDIA/TransformerEngine"
    kind: repository
---

## Problem & Motivation

Per-tensor FP8 (`fp8-delayed-vs-current-scaling-recipes`) forces an entire activation or gradient matrix to share one scaling factor, leaving extreme outlier channels to crush typical elements to zero. Software blockwise FP8 (`fp8-blockwise-training`, `1×128` activations and `128×128` weights) fixed this on Hopper (`SM 9.0`), but Hopper Tensor Cores cannot apply block scales natively inside the MMA instruction along `K`, requiring periodic promotion of partial sums to CUDA-core FP32 registers and extra kernel complexity.

**MXFP8** (standardized in the OCP Microscaling Specification v1.0) moves fine-grained scaling directly into Blackwell (`SM 10.0+`) Tensor Core hardware using a **32-element block** of `E4M3` values sharing a single unsigned 8-bit power-of-two exponent scale (`UE8M0`, i.e., pure exponent with zero mantissa bits). Because scaling happens per 32 elements on the fly with no cross-step history, MXFP8 eliminates delayed-scaling lag, isolates outliers 4× more finely than `1×128` tiles, and achieves native full-rate Tensor Core throughput.

## Mechanism & Clean-Room Architecture

For every linear operand (`X`, `W`, `dY`), the tensor is partitioned along the inner GEMM contraction dimension (`K`) into micro-blocks of `B = 32` contiguous elements:
1. Compute `amax = max(|block|)` over the 32 elements.
2. Convert `amax / E4M3_MAX` into a **power-of-two `UE8M0` exponent** `E = ceil(log2(amax / 448.0))` (note the critical choice of `ceil` vs `floor`/nearest exponent rounding—see Gotchas). The shared scale is `2^E` (exact bit-shift, zero mantissa rounding error in multiplication/division).
3. Divide the 32 elements by `2^E` and cast to `E4M3` (`float8_e4m3fn`).
4. Pass both the `E4M3` matrix and packed `UE8M0` scale tensor directly to Blackwell's block-scaled MMA instruction, which applies the scales natively inside the matrix multiply accumulator pipeline.

Because backward passes transpose `X` and `dY` for the weight gradient (`Wgrad = dY^T @ X`), MXFP8 requires **both row-wise (along `K`) and column-wise (along `M`)** block-32 representations of activations and gradients—each axis sees its own independent `UE8M0` block scales.

```python
import torch

def quantize_mxfp8_block32(x: torch.Tensor, block_size: int = 32, e4m3_max: float = 448.0):
    """Clean-room MXFP8 quantization along the last dimension (K divisible by 32)."""
    orig_shape = x.shape
    x_blk = x.float().reshape(-1, block_size)
    amax = x_blk.abs().amax(dim=-1, keepdim=True)

    # Power-of-two UE8M0 scale: ceil prevents clipping above e4m3_max (448.0)
    # Using default floor/round-to-nearest can systematically clip outliers or bias scale!
    raw_exp = torch.ceil(torch.log2(amax.clamp(min=2.0 ** -126) / e4m3_max))
    # Clamp to valid UE8M0 exponent range (with bias 127 in hardware storage)
    exp = raw_exp.clamp(min=-127.0, max=127.0)
    scale = torch.exp2(exp)

    q = (x_blk / scale).clamp(-e4m3_max, e4m3_max).to(torch.float8_e4m3fn)
    ue8m0_biased = (exp + 127.0).to(torch.uint8).squeeze(-1)
    return q.reshape(orig_shape), ue8m0_biased.reshape(*orig_shape[:-1], orig_shape[-1] // block_size)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Default OCP scale-conversion trap (trillion-token divergence)**: Naive implementations following generic power-of-two exponent extraction (e.g., taking `floor(log2(amax))` with fixed offset rather than exact `E4M3_MAX`-aware conversion) can clip peak elements in every block or leave up to 2× wasted dynamic range, accumulating subtle gradient bias that looks harmless in 1B-token sanity checks but diverges across multi-trillion-token runs (documented in `arXiv:2506.08027`).
- **Dual-axis quantization overhead**: `Fprop`/`Dgrad` contract over one dimension while `Wgrad` contracts over the token/batch dimension. Storing and computing both row-wise and col-wise MXFP8 buffers requires careful kernel fusion (e.g., producing both views in one pass over the activation) to avoid wiping out GEMM speedups with memory traffic.
- **Weight transpose symmetry**: Always check whether `W` is quantized identically across `Fprop` and `Dgrad`; mismatches between row-wise and col-wise scales violate exact forward-backward adjointness and inflate gradient variance.
- **High-precision islands remain mandatory**: Block-32 quantization still does not make `lm_head`, embeddings, MoE router gates, norms, or attention softmax safe in FP8. Keep those in BF16/FP32.

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `block_size` | `32` | Fixed by OCP MXFP8 hardware Tensor Core layout |
| `elem_format` | `E4M3` (fwd, weights, bwd) | Fine-grained block-32 scales make `E4M3` viable for gradients too |
| `scale_format` | `UE8M0` (power-of-two) | Pure exponent; hardware stores biased `uint8` (`exp + 127`) |
| `scale_rounding` | `ceil` (or improved `E4M3_MAX`-aligned mode) | Follow `arXiv:2506.08027` recipe; avoid naive floor/truncating conversion |
| `fp32_islands` | Embeddings, `lm_head`, norms, router, softmax | Keep outside MXFP8 casting |

## 100-Step Smoke Test

- Verify exact unit-test parity between a simulated `quantize_mxfp8_block32` dequantization and the fused kernel's output (especially checking edge blocks with `amax = 0`, subnormals, and values right at `2^k` boundaries).
- Run a 200-step A/B against BF16 on identical seeds: confirm loss tracks BF16 within `< 0.25%` relative error, grad norms overlap closely, and check for zero `UE8M0 == 255` (NaN sentinel) scales.

## When NOT to Use

- On Hopper (`SM 9.0`) or older GPUs without native MXFP8 block-scaled MMA instructions; use `fp8-blockwise-training` (`1×128`/`128×128`) on Hopper instead.
- If targeting extreme 4-bit Tensor Core throughput on Blackwell where `nvfp4-fp4-pretraining` is validated for your model size and token horizon (with higher stability risk).
- On custom research layers with unaligned inner dimensions not divisible by 32 (padding overhead can exceed compute savings).
