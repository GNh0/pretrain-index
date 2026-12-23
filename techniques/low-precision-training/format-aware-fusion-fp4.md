---
id: format-aware-fusion-fp4
name: "Format-Aware Fusion for Fast FP4 Pretraining"
hardware_backends: [cuda-hopper-blackwell]
category: low-precision-training
modalities:
  - text
era: 2026
summary: "Co-designs FP4 quantization producers directly with their scale domain (MXFP4, global NVFP4, or CTA-local NVFP4) and consumer Tensor Core operand layout so scale computation, packing, and saved backward state do not erase 4-bit GEMM speedups."
optimizes:
  - systems-throughput
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - Format-Aware Fusion
  - CTA-Local NVFP4
  - Fixed-Sign Hadamard Wgrad
secondary_categories:
  - memory-activation-kernels
scale_regimes:
  - large
scaling_verdict: regime-dependent
trades_off:
  - stability
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
  - fp8-fp4-underflow-nan
edges:
  requires: []
  synergizes_with:
    - nvfp4-fp4-pretraining
    - fused-transformer-block-kernels-liger
    - flash-attention-4-blackwell
  conflicts_with: []
  evolved_from:
    - nvfp4-fp4-pretraining
observations:
  - source_label: "Format-Aware Fusion for Fast FP4 Pretraining (Hu, 2026)"
    date: "2026-09"
    scale:
      params_total: "8B (Llama-3 family)"
      tokens: "160B"
      precision: "mxfp4 / nvfp4 (BF16 output projections + compiled CE)"
    outcome: mixed
    metric: "tokens_per_s_per_gpu_and_loss_gap"
    delta: "BF16 = 18.8K tok/s/GPU, TE NVFP4 = 27.6K, fastest custom route = 37.9K; MXFP4 + row-grad SR + fixed-sign 32-val Hadamard Wgrad hit 37.2K tok/s/GPU (86.3% BF16 MFU) with +2.11% loss vs BF16; TE + 4 final BF16 blocks hit 27.1K with +0.87% loss"
    notes: "Downstream task rankings differed from training-loss rankings, showing FP4 outcomes depend jointly on scale contract, operand, and execution path."
    source_url: "https://arxiv.org/abs/2610.00053"
    locator: "Abstract, submitted 2026-09-04"
assumptions:
  relies_on:
    - "Unfused quantization, scale-factor layout permutation, and duplicate backward activation saving dominate wall-clock step time when FP4 GEMMs accelerate."
    - "Cooperative-thread-array (CTA)-local scaling avoids costly global reduction barriers for NVFP4 Tensor Core operand emission."
  why_it_stalled: "Achieving near-2x speedup over BF16 (37.2K-37.9K vs 18.8K tok/s/GPU) currently exhibits a larger loss gap (+2.11%) than slower conservative Transformer Engine recipes (+0.87%)."
sources:
  - title: "Format-Aware Fusion for Fast FP4 Pretraining"
    url: "https://arxiv.org/abs/2610.00053"
    kind: paper
---

## Mechanism

Even when 4-bit Tensor Cores halve matrix-multiplication cycles relative to FP8 (or quarter them relative to BF16), naive FP4 training pipelines lose a large fraction of the speedup to **scale computation, 4-bit nibble packing, Tensor Core scale-layout swizzling, and redundant saved backward tensors**.

**Format-Aware Fusion** co-designs each quantization producer kernel directly with its hardware scale contract and consumer GEMM layout across three formats:

1. **Native `MXFP4`:** Uses 32-element blocks with power-of-two `UE8M0` scales, fusing packing and layout swizzling directly in the epilogue; pairing with **row-gradient stochastic rounding** and a **fixed-sign 32-value Hadamard Wgrad preconditioner** achieves `37.2K tok/s/GPU` on Llama-3 8B (`86.3%` BF16 MFU).
2. **Global `NVFP4`:** Computes a tensor-wide FP32 global scale alongside 16-element `E4M3` micro-scales, matching Transformer Engine's accuracy-oriented contract (`+0.87%` loss gap with four final BF16 blocks at `27.1K tok/s/GPU`).
3. **CTA-Local `NVFP4`:** Scopes scale calculation locally within each cooperative thread array (CTA) to eliminate cross-SM global absmax reductions, enabling the fastest custom execution paths (`37.9K tok/s/GPU`).

## Minimal Clean-Room Pseudocode

```python
import torch

def fixed_sign_hadamard_32(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Conceptual 32-element fixed-sign Walsh-Hadamard transform (Wgrad preconditioner).

    x: [..., 32] tensor aligned to MXFP4 block width.
    signs: [32] fixed Rademacher vector in {-1, +1}.
    """
    y = x.float() * signs
    # 5 butterfly stages for length-32 FWHT
    h = 1
    while h < 32:
        y = y.view(*y.shape[:-1], -1, 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).view(*x.shape)
        h *= 2
    return (y * (32 ** -0.5)).to(x.dtype)

def mxfp4_row_scale_sim(x: torch.Tensor, block_size: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Power-of-two UE8M0 block scale computation (round-up exponent to avoid clipping)."""
    xb = x.float().reshape(-1, block_size)
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    # E2M1 max magnitude = 6.0 -> UE8M0 exponent ceil(log2(amax / 6.0))
    exp = torch.ceil(torch.log2(amax / 6.0))
    scale = torch.pow(2.0, exp)
    return xb / scale, scale
```

## Hyperparameter Knobs & Safe Defaults

- **Output projections & loss:** Keep `lm_head` / output projections in BF16 alongside compiled/fused cross-entropy.
- **Fast vs accurate Pareto point:**
  - *Throughput-first:* `MXFP4` + row-grad SR + fixed-sign 32-value Hadamard Wgrad (`~2.0x` BF16 throughput, `+2.11%` loss gap).
  - *Quality-first:* `NVFP4` with `4` final BF16 blocks (`~1.44x` BF16 throughput, `+0.87%` loss gap).
- **Fixed-sign vs random Hadamard:** Using a fixed Rademacher sign pattern eliminates per-step RNG overhead while stabilizing Wgrad micro-scaling blocks.

## 100-Step Smoke Test

- Verify **fwht orthogonality**: because the forward map is `H D` (where `D = diag(signs)` and `H` is symmetric orthonormal), verify the inverse `D H (H D x) = x` via `fixed_sign_hadamard_32(fixed_sign_hadamard_32(x, s), torch.ones_like(s)) * s` recovers `x` within `1e-5`.
- Benchmark standalone quantization producer + GEMM vs fused epilogue: confirm saved backward memory drops and step throughput moves toward `~2x` BF16 rather than stalling near `1.0-1.3x`.

## Tradeoffs, Failure Modes & Scale Behavior

- **Training loss != downstream ranking:** The paper explicitly documents that downstream benchmark rankings diverged from raw training-loss rankings across FP4 recipes—always evaluate zero-shot/downstream suites, not just cross-entropy loss.
- **Accuracy vs speed gap:** Nearly `2x` throughput (`37.2K tok/s/GPU`) with `MXFP4` incurred `+2.11%` loss gap vs BF16, whereas Transformer Engine `NVFP4` with 4 BF16 trailing blocks achieved `+0.87%` at `27.1K tok/s/GPU`.
- **Single-scale validation:** Tested on Llama-3-family `8B` up to `160B` tokens; multi-trillion-token frontier MoE convergence of CTA-local scaling remains open.
