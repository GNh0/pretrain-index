---
id: full-stack-fp4-lora-svd
name: "Full-Stack FP4 (LoRA-SVD Projections, NVFP4 AdamW/Root & Mixed Attention)"
hardware_backends: [cuda-hopper-blackwell]
category: low-precision-training
modalities:
  - text
era: 2026
summary: "Extends NVFP4 pre-training beyond linear projections into persistent AdamW optimizer states, direct NVFP4 Root/Muon orthogonalization iterations, and mixed-precision attention, using compact BF16 LoRA-SVD subspace protection to cut the linear-only loss gap from 1.40% to 0.61%."
optimizes:
  - systems-throughput
  - compute-efficiency
  - stability
evidence_tier: T2_single_ablation
aliases:
  - Full-Stack FP4
  - LoRA-SVD
  - NVFP4 Root
secondary_categories:
  - optimizers
  - memory-activation-kernels
scale_regimes:
  - small-mid
scaling_verdict: untested-at-scale
trades_off:
  - stability
blast_radius: optimizer-loop
symptoms_addressed:
  - fp8-fp4-underflow-nan
  - oom-activation-memory
  - low-mfu
edges:
  requires:
    - nvfp4-fp4-pretraining
  synergizes_with:
    - muon-optimizer
    - qk-norm
  conflicts_with: []
  evolved_from:
    - nvfp4-fp4-pretraining
observations:
  - source_label: "Full-Stack FP4: Stable LLM Pretraining with Quantized Projections, Optimizers, and Attention (Ding et al., 2026)"
    date: "2026-08"
    scale:
      params_total: "3B"
      tokens: "64B"
      precision: "nvfp4 (projections + AdamW + Root/Muon + mixed attention)"
      hardware: "NVIDIA RTX 5090 (native Blackwell consumer FP4)"
    outcome: positive
    metric: "loss_gap_and_optimizer_efficiency"
    delta: "LoRA-SVD cut linear-only loss gap 1.40% -> 0.61%; on 3B/64B tokens BF16 vs Full-Stack FP4 reached 2.267 vs 2.286 (0.838% gap), zero-shot ppl 26.675 vs 26.665 (-0.10 pp acc); RTX 5090 showed 2.50-2.83x Root speedup and 37.9-42.5% lower AdamW peak memory"
    notes: "Directly addresses NVFP4 orthogonal optimizer iterations (Root/Muon) via shape-dependent coefficients and clipping, plus an ordered square-root/tile-mean/Hadamard pipeline for NVFP4 AdamW moments."
    source_url: "https://arxiv.org/abs/2607.04422"
    locator: "Abstract, v2 (submitted 2026-07-05, revised 2026-08-07)"
assumptions:
  relies_on:
    - "A compact low-rank subspace extracted via SVD captures high-energy projection directions most sensitive to 4-bit rounding error."
    - "Shape-dependent Newton-Schulz/Root coefficients and clipping prevent instability when polynomial orthogonalization runs directly in NVFP4."
  why_it_stalled: "Validated up to 3B / 64B tokens on RTX 5090; frontier-scale validation on 10B-100B+ MoEs and multi-trillion-token horizons remains open."
sources:
  - title: "Full-Stack FP4: Stable LLM Pretraining with Quantized Projections, Optimizers, and Attention"
    url: "https://arxiv.org/abs/2607.04422"
    kind: paper
---

## Mechanism

Prior NVFP4 recipes focused primarily on Transformer linear projections (`Fprop`/`Dgrad`/`Wgrad`), leaving optimizer states, optimizer matrix iterations (e.g., Muon/Root Newton-Schulz), and attention forward-backward paths in BF16/FP32. **Full-Stack FP4** modularizes all four components into dedicated NVFP4 recipes:

1. **Projections with LoRA-SVD:** Keeps the full-shape linear GEMM in NVFP4 while protecting a compact rank-$r$ subspace in BF16 (initialized/maintained via SVD of the dominant directions), cutting the linear-only BF16 loss gap from **1.40%** down to **0.61%**.
2. **NVFP4 AdamW Momentum Storage:** Stores persistent optimizer moment buffers in NVFP4 via an **ordered square-root, tile-mean, and Hadamard pipeline**, compressing dynamic range before 4-bit quantization and lowering AdamW peak memory by **37.9–42.5%**.
3. **Direct NVFP4 Root/Muon Computation:** Runs matrix orthogonalization iterations directly on NVFP4 Tensor Cores by introducing **shape-dependent polynomial coefficients and clipping**, yielding **2.50–2.83× Root speedup** over optimized BF16 on an RTX 5090.
4. **Mixed-Precision Attention:** Quantizes bulk attention GEMMs while retaining softmax-sensitive operations in BF16 to prevent exponent overflow or probability collapse.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn.functional as F

def lora_svd_nvfp4_linear(
    x: torch.Tensor,          # [B, T, D_in]
    w_q: torch.Tensor,        # [D_out, D_in] NVFP4-dequantized full-shape weight
    u_r: torch.Tensor,        # [D_out, r] compact BF16 left singular factors * sqrt(s)
    v_r: torch.Tensor,        # [r, D_in] compact BF16 right singular factors * sqrt(s)
) -> torch.Tensor:
    """Protect a compact rank-r subspace in BF16 while running full GEMM in NVFP4."""
    y_fp4 = F.linear(x, w_q)
    y_corr = F.linear(F.linear(x.to(v_r.dtype), v_r), u_r)
    return y_fp4 + y_corr.to(y_fp4.dtype)

def nvfp4_adamw_state_precondition(m: torch.Tensor, tile: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Conceptual ordered sqrt -> tile-mean -> sign-preserving transform for moment storage."""
    orig = m.shape
    mt = m.float().reshape(-1, tile)
    # Signed square-root compresses heavy tails before block quantization
    ms = torch.sign(mt) * torch.sqrt(mt.abs() + 1e-12)
    tile_mean = ms.mean(dim=-1, keepdim=True)
    return (ms - tile_mean).reshape(orig), tile_mean
```

## Hyperparameter Knobs & Safe Defaults

- **LoRA-SVD rank (`r`):** Keep `r` compact relative to hidden width so BF16 branch FLOPs remain minor while absorbing dominant singular modes.
- **Root/Muon iteration clipping:** Apply shape-dependent polynomial coefficients and magnitude clipping before each NVFP4 matmul inside the orthogonalizer to prevent polynomial overshoot.
- **Attention boundary:** Retain softmax score scaling, log-sum-exp, and normalization strictly in BF16/FP32.

## 100-Step Smoke Test

- Verify **AdamW state round-trip**: reconstruct moments from the ordered sqrt/tile-mean/Hadamard pipeline and confirm relative L2 reconstruction error stays small and unbiased across 100 steps.
- Compare **Root/Muon orthogonality residual** `||X^T X - I||_F` between BF16 and clipped NVFP4 iterations over 100 steps; confirm iterates remain bounded with zero NaNs.
- Track loss gap against a BF16 baseline: linear-only with LoRA-SVD should tighten significantly relative to bare NVFP4 (`1.40% -> 0.61%` reported in the paper).

## Tradeoffs, Failure Modes & Scale Behavior

- **Memory vs complexity:** Quantizing AdamW moments yields large savings (`37.9–42.5%` peak memory on single-GPU RTX 5090), but requires carefully ordered transforms (sqrt, tile-mean, Hadamard) to avoid silent variance distortion.
- **Scale horizon:** Full-Stack FP4 is demonstrated at **3B / 64B tokens** (`2.286` vs `2.267` BF16 loss, `0.838%` gap); stability on `10B–100B+` sparse MoEs and multi-trillion-token cooldowns remains an open verification target.
