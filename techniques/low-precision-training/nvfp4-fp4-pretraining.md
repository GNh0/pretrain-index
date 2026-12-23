---
id: nvfp4-fp4-pretraining
name: Native FP4 / NVFP4 Pre-training (2D Block Scaling + RHT + Stochastic Rounding)
hardware_backends: [cuda-hopper-blackwell, amd-rocm]
category: low-precision-training
modalities:
  - text
  - multimodal
era: 2025
summary: "Enables end-to-end 4-bit floating-point (E2M1) pre-training on Blackwell-class GPUs by combining 16-element micro-blocks with E4M3 scales, 2D 16x16 weight block scaling, Random Hadamard Transform outlier rotation, stochastic rounding on gradients, and selective BF16/FP8 layers."
optimizes:
  - systems-throughput
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - NVFP4 / MXFP4 Training
  - NVFP4 Pre-training
  - FP4 Training
  - MXFP4 Training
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
  requires: []
  synergizes_with:
    - qk-norm
    - gated-attention
    - ufp4-uniform-fp4-shrinkage-bias
    - full-stack-fp4-lora-svd
    - format-aware-fusion-fp4
  conflicts_with: []
  evolved_from:
    - fp8-blockwise-training
observations:
  - source_label: "Pretraining Large Language Models with NVFP4 (NVIDIA)"
    date: "2025-09"
    scale:
      params_total: "12B hybrid Mamba-Transformer"
      tokens: "10T"
      precision: "nvfp4 (E2M1 + E4M3 micro-scales)"
      hardware: "Blackwell (sm_100)"
    outcome: positive
    metric: "val_loss_and_downstream_vs_fp8"
    delta: "Tracked FP8 baseline validation loss within 1% during the stable phase (just over 1.5% during the final LR decay) and matched MMLU-Pro (62.58 vs 62.62) and math accuracy across a full 10-trillion-token run, while coding trailed FP8 (Code 56.67 vs 59.52; the authors suspect noisy evaluation); removing stochastic rounding or RHT caused clear loss degradation"
    notes: "Roughly ~15% of linear layers (predominantly toward the end of the network, plus embeddings/lm_head/norms/attention) were kept in higher precision (BF16/FP32), and switching the final cooldown phase to higher precision closed any residual gap."
    source_url: "https://arxiv.org/abs/2509.25149"
    locator: "Section 3-5, Figure 1-6, Table 2"
  - source_label: "Pretraining large language models with MXFP4 on Native FP4 Hardware (Cim et al., 2026)"
    date: "2026-08"
    scale:
      params_total: "8B (Llama 3.1-8B)"
      precision: "mxfp4 (native)"
      hardware: "AMD Instinct MI355X"
    outcome: mixed
    metric: "wgrad_divergence_and_hadamard_stability"
    delta: "Quantizing Wgrad is the primary driver of convergence degradation (Fprop+Dgrad alone add only modest token overhead); stochastic rounding and randomized Hadamard failed on Wgrad while deterministic Hadamard consistently restored stability"
    notes: "Controlled progressive study (Fprop -> Dgrad -> Wgrad) on C4 using native MXFP4 hardware without software emulation; suggests instability arises from structured micro-scaling errors along sensitive gradient paths."
    source_url: "https://arxiv.org/abs/2605.09825"
    locator: "Abstract, v4 (submitted 2026-05-11, revised 2026-08-12)"
  - source_label: "What Matters for NVFP4 Training? (Agrusa et al., 2026)"
    date: "2026-10"
    scale:
      params_total: "Dense 8B & 30B-A3B MoE"
      tokens: "up to 1T"
      precision: "nvfp4"
    outcome: positive
    metric: "loss_gap_vs_bf16"
    delta: "Achieved strongest reported FP4-vs-BF16 loss gap at 8B dense / 30B-A3B MoE scale up to 1T tokens using unbiased gradient estimation with lower quantization error than stochastic rounding"
    notes: "Confirms selective high-precision layers are still required at scale and that backward tensors do not benefit equally from de-biasing."
    source_url: "https://arxiv.org/abs/2610.24343"
    locator: "Abstract, submitted 2026-10-17"
  - source_label: "Nemotron 3 Ultra (NVIDIA, 2026)"
    date: "2026-06"
    scale:
      params_total: "550B MoE"
      params_active: "55B"
      tokens: "20T"
      seq_len: 1048576
      precision: "nvfp4"
    outcome: positive
    metric: "frontier_production_adoption"
    delta: "Shipped NVFP4 pre-training at 550B/55B frontier scale over 20T tokens (1M context) alongside LatentMoE and MTP, delivering up to ~6x higher inference throughput than comparable open LLMs"
    notes: "Hybrid Mamba-Attention MoE with open base, post-trained, and quantized checkpoints."
    source_url: "https://arxiv.org/abs/2606.15007"
    locator: "Abstract, submitted 2026-06-12"
sources:
  - title: "Pretraining Large Language Models with NVFP4"
    url: "https://arxiv.org/abs/2509.25149"
    kind: paper
  - title: "Pretraining large language models with MXFP4 on Native FP4 Hardware"
    url: "https://arxiv.org/abs/2605.09825"
    kind: paper
  - title: "What Matters for NVFP4 Training? A Comparative Study of Low-Precision Pretraining Recipes"
    url: "https://arxiv.org/abs/2610.24343"
    kind: paper
  - title: "Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning"
    url: "https://arxiv.org/abs/2606.15007"
    kind: report
---

## Mechanism

The AMD backend refers to the MI355X MXFP4 experiment below. Native NVFP4 requires Blackwell-class hardware.

FP4 (`E2M1`) has only **16 representable values** (`±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`), so naive FP4 pre-training suffers severe quantization bias, outlier clipping, and forward/backward transpose mismatch. NVIDIA's NVFP4 pre-training recipe solves all four failure modes simultaneously:

1. **Micro-block FP4 with E4M3 scales:** Quantizes every contiguous block of `16` values in `E2M1` paired with a higher-precision `E4M3` block scale (superior to MXFP4's coarser 32-element power-of-two `UE8M0` scales) plus a global FP32 tensor scale.
2. **2D `16 × 16` Weight Block Scaling:** Weights are transposed between forward (`X W^T`) and dgrad (`dY W`); 1D row-wise scaling produces inconsistent dequantized weights across forward vs backward. Scaling weights in symmetric `16 × 16` 2D blocks makes forward and backward quantization strictly identical!
3. **Random Hadamard Transform (RHT):** Applies a fast orthogonal `16 × 16` random-sign Walsh-Hadamard rotation (`H D`) to the `Wgrad` (and/or activation) GEMM inner dimension so rare massive outliers are smeared across all 16 elements before quantization (`(X H)(H^T W)` preserves exact inner products).
4. **Stochastic Rounding (SR) on Gradients:** Round-to-nearest systematically zeroes tiny gradient updates below half an FP4 ULP over millions of steps. Applying unbiased stochastic rounding to backward gradient tensors prevents premature convergence stalls.
5. **Selective High-Precision Islands:** Retain embeddings, `lm_head`, norms, attention, and a small subset of sensitive blocks (notably the first/last few layers) in BF16/FP8, and optionally switch to BF16/FP8 during final WSD annealing.

## Minimal Clean-Room Pseudocode

```python
import torch

def stochastic_round_to_grid(x: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    # Conceptual unbiased stochastic rounding onto sorted representable FP4 values (E2M1)
    idx_hi = torch.searchsorted(grid, x).clamp(1, grid.numel() - 1)
    idx_lo = idx_hi - 1
    lo, hi = grid[idx_lo], grid[idx_hi]
    prob_hi = ((x - lo) / (hi - lo + 1e-12)).clamp(0.0, 1.0)
    choose_hi = torch.rand_like(x) < prob_hi
    return torch.where(choose_hi, hi, lo)
```

## Hyperparameter Knobs & Safe Defaults

- **Block size:** `1 × 16` for activations/gradients, `16 × 16` 2D blocks for weights (NVFP4 hardware native on Blackwell `sm_100`).
- **Hadamard block size:** `16 × 16` RHT applied to `Wgrad` GEMM inputs (`dY^T X`) is the critical outlier safeguard.
- **High-precision cooldown:** Switching from NVFP4 to BF16/FP8 for the final 5–10% cooldown tokens recovers virtually all remaining quantization floor.

## 100-Step Smoke Test

- Run a 500-step controlled comparison against BF16/FP8 on identical micro-batches: verify **zero bias** in mean gradient norm across layers, confirm forward and backward weight dequantizations match bit-for-bit (`2D 16×16` check), and verify relative loss gap stays `< 1%` (if loss diverges sharply after step 100, stochastic rounding on backward gradients is usually missing or broken).

## Tradeoffs, Failure Modes & Scale Behavior

- Requires Blackwell (`sm_100`) or newer native FP4 Tensor Cores for real wall-clock speedups; emulating FP4 on Hopper/Ampere is strictly useful for numerical/loss ablations, not throughput.
- Co-designing NVFP4 with orthogonalized optimizers (`muon-optimizer`) remains an active open frontier (see `open-problems/fp4-orthogonal-optimizer-co-design`).
