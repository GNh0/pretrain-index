---
id: flash-attention-training-backward
name: IO-Aware Tiled Attention & FlashAttention-2/3 Backward Pass
hardware_backends: [cuda-ampere-ada, cuda-hopper-blackwell]
category: memory-activation-kernels
modalities:
  - modality-agnostic
era: 2022
summary: "Computes exact softmax attention in on-chip SRAM tiles without ever materializing the O(S^2) attention matrix in HBM, saving only O(S) log-sum-exp stats for fast recomputation during backward and reaching >70% H100 TFLOPs via Hopper warp specialization (FA3)."
optimizes:
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - FlashAttention
  - FlashAttention-2
  - FlashAttention-3
  - FA3
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: distributed-kernel
symptoms_addressed:
  - oom-activation-memory
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - context-parallelism-ring-ulysses
    - grouped-query-attention
    - selective-activation-checkpointing
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "FlashAttention-2 (Dao, ICLR 2024)"
    date: "2023-07"
    scale:
      seq_len: 16384
      precision: "bf16/fp16"
      hardware: "A100"
    outcome: positive
    metric: "attention_tflops_and_memory"
    delta: "2x faster than FlashAttention-1 (reaching 50%-73% theoretical peak TFLOPs on A100) while reducing attention activation memory from O(S^2) to O(S)"
    notes: "Swapped outer/inner loops so backward parallelizes across sequence length and avoids atomic-add contention on dQ."
    source_url: "https://arxiv.org/abs/2307.08691"
    locator: "Section 3-4, Figure 5-6"
  - source_label: "FlashAttention-3 (Shah et al., NeurIPS 2024)"
    date: "2024-07"
    scale:
      seq_len: 16384
      precision: "bf16 / fp8"
      hardware: "H100 (sm_90)"
    outcome: positive
    metric: "h100_utilization"
    delta: "1.5x-2.0x faster than FA2 on H100 (up to 740 TFLOPs BF16 / ~1.2 PFLOPs FP8) using TMA async producer-consumer warp specialization and incoherent FP8 blockwise processing"
    notes: "Overlaps softmax special-function unit (SFU) exp2 ops with WGMMA Tensor Core tiles."
    source_url: "https://doi.org/10.52202/079017-2193"
    locator: "Section 3-4, Figure 6-7"
sources:
  - title: "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"
    url: "https://doi.org/10.52202/068431-1189"
    kind: paper
  - title: "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning"
    url: "https://arxiv.org/abs/2307.08691"
    kind: paper
  - title: "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision"
    url: "https://doi.org/10.52202/079017-2193"
    kind: paper
---

## Mechanism

Ampere supports the FA2 path. The FA3 path described here requires Hopper features including TMA and WGMMA.

Standard attention writes the `[B, H, S, S]` score and softmax probability matrices to HBM, making it severely memory-bandwidth bound and quadratic in activation memory (`O(S^2)`). FlashAttention tiles `Q, K, V` into on-chip SRAM blocks and maintains running online softmax statistics `(m_i, l_i)` so the `S × S` matrix is **never written to HBM**. During the backward pass, instead of storing `P ∈ R^{S×S}`, the kernel stores only the `O(S)` vector `L = logsumexp(Q K^T)` and recomputes `P` inside SRAM on the fly—trading cheap extra compute for massive HBM savings and net wall-clock speedup.

**Why FA2/FA3 matters for pre-training architecture choices:** Any attention modification that sits *inside* the `S × S` inner loop (like `logit-softcapping` or dense additive attention bias matrices) breaks standard fused FlashAttention kernels unless explicitly supported (e.g., FlexAttention / custom FA3 epilogues), whereas modifications *outside* the inner loop (`qk-norm`, `gated-attention`, `rope-and-context-extension`) preserve 100% peak FlashAttention throughput!

## Minimal Clean-Room Pseudocode

```python
# PyTorch varlen / packed-document FlashAttention dispatch (zero cross-document leakage)
# Prefer flash_attn_varlen_func or torch.nn.attention.flex_attention over dense 4D boolean masks!
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
```

## Hyperparameter Knobs & Safe Defaults

- **Never pass a dense `[B, 1, S, S]` float/bool mask** into `F.scaled_dot_product_attention` when packing documents: that silently disables FlashAttention and falls back to `O(S^2)` math/mem-efficient kernels! Use `flash_attn_varlen_func(cu_seqlens)` or `torch.nn.attention.flex_attention` block masks instead.
- **Deterministic backward caveat:** FA2/FA3 backward uses non-deterministic atomic reductions for `dQ` by default (slightly different BF16 rounding order across steps). Pass `deterministic=True` only when debugging bit-exact reproducibility (costs ~10–15% backward speed).

## 100-Step Smoke Test

- Wrap your attention call in `sdpa_kernel([SDPBackend.FLASH_ATTENTION])` for 1 test step (fails loudly if PyTorch would otherwise silently fall back to math SDPA!) and verify peak HBM scales linearly (`O(S)`) rather than quadratically when doubling sequence length `S`.

## Tradeoffs, Failure Modes & Scale Behavior

- Head dimensions must match kernel-supported sizes (`64, 96, 128, 192, 256`; `d_head = 128` is universally best-tuned on Ampere/Hopper/Blackwell).
- **FP8 FA3 backward caution:** FP8 attention is well-validated for forward/inference, while FP8 attention *backward* still requires careful blockwise/Hadamard handling (DeepSeek-V3 and NVIDIA NVFP4 both keep attention ops in BF16 during training!).
