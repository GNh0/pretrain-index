---
id: dropless-moe-megablocks
name: "Dropless Block-Sparse MoE (MegaBlocks dMoE)"
hardware_backends: [cuda-ampere-ada, cuda-hopper-blackwell, tpu]
category: moe-routing
modalities:
  - text
  - multimodal
era: 2022
summary: "Reformulates irregular MoE token-to-expert computation as block-sparse matrix multiplications using custom GPU kernels, executing every routed token with zero capacity-factor dropping and minimal padding waste."
optimizes:
  - sample-efficiency
  - systems-throughput
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - MegaBlocks
  - dMoE
  - Dropless MoE
  - Grouped GEMM MoE
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
  - moe-router-collapse
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - fused-distributed-load-balancing-moe-kernel
    - fine-grained-and-shared-experts-moe
    - aux-loss-free-moe-balancing
    - global-batch-moe-load-balancing
    - moe-router-z-loss
    - expert-parallelism-deepep
  conflicts_with: []
  evolved_from:
    - moe-aux-load-balance-loss
observations:
  - source_label: "MegaBlocks: Efficient Sparse Training with Mixture-of-Experts (Gale et al., 2022)"
    date: "2022-11"
    scale:
      params_total: "Transformer MoE benchmarks (GPT-style)"
      precision: "bf16/fp16"
    outcome: positive
    metric: "step_throughput_and_loss"
    delta: "Matched or beat capacity-factor dropped MoEs in wall-clock speed (up to ~40% faster than Tutel depending on imbalance/capacity factor) while completely eliminating token dropping"
    notes: "Uses block-sparse SDD/DSD/DDD kernels (later widely generalized to CUTLASS/Triton grouped GEMM)."
    source_url: "https://arxiv.org/abs/2211.15841"
    locator: "Sections 3-5"
assumptions:
  relies_on:
    - "GPU block-sparse or grouped-GEMM kernels efficiently handle variable M-dimensions per expert without padding to a global max."
    - "Load balancing keeps severe single-rank stragglers from stalling EP synchronization or exceeding scratchpad memory."
  why_it_stalled: "Early MoE frameworks (GShard, Switch, Tutel) relied on fixed-shape batched GEMMs, forcing practitioners to set a hard capacity factor and either waste FLOPs on padding or silently drop overflow tokens."
sources:
  - title: "MegaBlocks: Efficient Sparse Training with Mixture-of-Experts"
    url: "https://arxiv.org/abs/2211.15841"
    kind: paper
---

## Problem & Motivation

Traditional MoE layers batch experts with fixed-shape 3D `bmm` tensors `[E, C, d]` where capacity `C = capacity_factor * (T * K / E)`. This forces an ugly trade-off:

- **Small `capacity_factor` (e.g., `1.0 – 1.25`):** Fast static shapes, but overflowing tokens are **silently dropped**—skipping FFN computation completely, corrupting training gradients, and degrading quality on rare/hard tokens that happen to pile onto one specialist expert.
- **Large `capacity_factor` (e.g., `2.0+`):** Avoids dropping, but pads almost every expert tensor with zeros, wasting **50%+ of FLOPs and HBM**.

**MegaBlocks (dMoE)** resolves the dilemma by expressing variable-length expert assignments as a **block-sparse** (or grouped) matrix multiplication where each expert's tile rows match its actual assigned tokens—zero dropped tokens and only tiny block-rounding padding.

## Mechanism & Clean-Room Architecture

Given `T` tokens each routed to `K` experts (`T * K` token-expert pairs):

1. **Sort / permute (`scatter`):** Sort token rows by assigned expert ID `e in [0, E-1]`, producing a contiguous permuted activation buffer `x_perm` and an expert token count vector `tokens_per_expert` of shape `[E]`.
2. **Block-sparse / grouped GEMM:** Treat the stacked expert weights as a block-diagonal sparse matrix (blocks aligned to GPU Tensor Core tiles, e.g., `128 × 128`), running only the populated tiles (`SDD`/`DSD` in MegaBlocks or `torch._grouped_mm` / CUTLASS grouped GEMM in modern stacks).
3. **Unpermute & weighted combine (`gather`):** Multiply each slot's output by its routing gate weight and `scatter_add` back into the original token order `[T, d]`.

Because every token gets processed regardless of routing skew, the **capacity-factor hyperparameter disappears** completely, and the model optimizes cleanly with zero silent information loss.

```python
import torch


def dropless_moe_reference(
    x: torch.Tensor,              # [T, d]
    topk_indices: torch.Tensor,   # [T, K]
    topk_weights: torch.Tensor,   # [T, K]
    w_up: torch.Tensor,           # [E, d, d_ff]
    w_down: torch.Tensor,         # [E, d_ff, d]
) -> torch.Tensor:
    """Logical permutation flow of dropless / grouped-GEMM MoE.

    Production replaces the Python loop over expert slices with a single
    block-sparse (MegaBlocks/stk) or grouped GEMM kernel (CUTLASS/Triton).
    """
    t, d = x.shape
    k = topk_indices.size(1)
    n_experts = w_up.size(0)

    # Flatten (token, slot) assignments and sort by expert ID
    flat_experts = topk_indices.reshape(-1)
    order = torch.argsort(flat_experts, stable=True)
    sorted_experts = flat_experts[order]
    sorted_tok_ids = order // k
    sorted_weights = topk_weights.reshape(-1)[order]

    x_perm = x.index_select(0, sorted_tok_ids)
    counts = torch.bincount(sorted_experts, minlength=n_experts).tolist()

    y_perm = torch.empty_like(x_perm)
    offset = 0
    for e, cnt in enumerate(counts):
        if cnt == 0:
            continue
        x_e = x_perm[offset : offset + cnt]
        # Replace per-expert matmul with MegaBlocks block-sparse / grouped GEMM
        h_e = torch.nn.functional.gelu(x_e @ w_up[e])
        y_perm[offset : offset + cnt] = h_e @ w_down[e]
        offset += cnt

    y_perm = y_perm * sorted_weights.unsqueeze(-1).to(y_perm.dtype)
    out = torch.zeros(t, d, device=x.device, dtype=x.dtype)
    out.index_add_(0, sorted_tok_ids, y_perm)
    return out
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Dropless does NOT remove the need for load balancing:** Even with zero dropped tokens, severe imbalance creates **tail-latency stragglers** across Expert Parallel ranks (every GPU waits on the rank holding the overloaded expert) and spikes peak activation HBM on that rank, risking sudden mid-run OOM. Always pair dMoE with `aux-loss-free-moe-balancing` or `global-batch-moe-load-balancing`.
- **Dynamic tensor shapes break CUDA Graphs / naive `torch.compile`:** Variable `tokens_per_expert` slices require dynamic-shape-aware grouped GEMM kernels with device-side offset metadata (`row_offsets`) rather than host-synchronized `.tolist()` calls (which cause pipeline stalls!).
- **Pad strictly to tile multiple, not global max:** MegaBlocks rounds each expert's row count up only to the kernel's tile height (e.g., `128`), keeping waste `< E * tile / (T * K)`. With ultra-fine-grained experts (`E = 256`) and small micro-batches, tile rounding can still become noticeable—verify `actual_tokens / padded_tile_tokens`.
- **Deterministic tie-breaking in sort:** Use stable sorting or deterministic atomics if debugging exact step reproducibility; scatter-add accumulation in BF16 across `K` slots can introduce tiny ordering drift.

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `block_size` | `128` | `64 – 128` (GPU Tensor Core tile) | Padding granularity per expert |
| `capacity_factor` | None (dropless) | Omitted in dMoE | Zero silent token dropping |
| `backend` | Grouped GEMM / MegaBlocks `stk` | CUTLASS/Triton grouped GEMM on Hopper/Blackwell | Eliminates per-expert kernel launch overhead |
| `aux_balance` | Aux-loss-free bias or global LBL | Required for EP memory safety | Caps worst-case rank activation peak & straggler time |

## 100-Step Smoke Test

1. Assert `dropped_tokens == 0` on every step regardless of routing skew.
2. Measure peak HBM per rank over 100 steps and log `max(rank_tokens) / mean(rank_tokens)`; if `> 1.5`, tighten load balancing before running longer sequences.
3. Profile one forward+backward step to confirm zero `.item()` / `.tolist()` host-device syncs inside the permutation path and verify grouped GEMM launches in `O(1)` CUDA kernels (not `E` separate launches).

## When NOT to Use

- **Static-shape accelerator stacks (e.g., older XLA/TPU v3-v4 setups):** Fully static tensor shapes still heavily favor capacity-factor padding or `expert-choice-routing` unless ragged/grouped matmul kernels (e.g., Pallas Megablox) are available.
- **Unbalanced routers with razor-thin HBM headroom:** Without memory caps or balanced routing, a transient routing burst onto one rank can OOM an otherwise healthy training job.
