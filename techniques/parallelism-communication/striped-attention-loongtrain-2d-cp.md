---
id: striped-attention-loongtrain-2d-cp
name: "Striped Attention & 2D Head-Context Parallelism (LoongTrain)"
hardware_backends: [cuda-multi-node]
category: parallelism-communication
modalities:
  - text
  - multimodal
  - video
era: 2023
summary: "Eliminates the triangular causal FLOP imbalance of vanilla Ring Attention by permuting tokens into interleaved stripes across ranks (Striped Attention), while LoongTrain composes 2D Head-Context Parallelism with Double-Ring CP to hide inter-node KV traffic inside intra-node rings without exhausting GQA KV heads."
optimizes:
  - systems-throughput
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Striped Attention
  - LoongTrain
  - 2D Head-Context Parallelism
  - Double-Ring Attention
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: distributed-kernel
symptoms_addressed:
  - oom-activation-memory
  - low-mfu
  - long-context-degradation
edges:
  requires: []
  synergizes_with:
    - flash-attention-training-backward
    - 5d-parallelism-topology-mapping
    - rope-and-context-extension
  conflicts_with: []
  evolved_from:
    - context-parallelism-ring-ulysses
observations:
  - source_label: "Striped Attention (Brandon et al., MIT CSAIL, 2023)"
    date: "2023-11"
    scale:
      params_total: "7B-13B LLaMA-style causal Transformers"
      seq_len: "32K-256K"
      precision: "bf16"
    outcome: positive
    metric: "causal_ring_throughput"
    delta: "Permuting tokens into interleaved stripes removed causal triangular FLOP imbalance across GPUs, delivering substantial throughput speedups over standard Ring Attention on long causal sequences"
    notes: "Every rank receives equal early, middle, and late sequence positions so causal masking drops approximately the same fraction of blocks on every GPU at every ring step."
    source_url: "https://arxiv.org/abs/2311.09431"
    locator: "Section 3-4, Table 1-3"
  - source_label: "LoongTrain (Gu et al., ByteDance, 2024)"
    date: "2024-06"
    scale:
      params_total: "7B-70B LLMs (up to 128 GPUs)"
      seq_len: "128K-1M"
      precision: "bf16"
    outcome: positive
    metric: "long_context_mfu_and_scaling"
    delta: "2D Head-Context Parallelism (Double-Ring Attention + Head Parallelism) scaled long-context training efficiently across multi-node clusters even under aggressive GQA where Ulysses stalls"
    notes: "Replaces full-sequence flat ring communication with a hierarchical inner (intra-node NVLink) and outer (inter-node IB) double ring."
    source_url: "https://arxiv.org/abs/2406.18485"
    locator: "Section 3-5, Experiments"
assumptions:
  relies_on:
    - "Exact token permutation and inverse un-permutation synchronized with RoPE position IDs"
    - "Attention kernel supporting arbitrary per-step causal or off-diagonal block masks (FlashAttention varlen / FlexAttention)"
    - "Sequence length S large enough that O(S^2) attention dominates linear FFN compute"
  why_it_stalled: "GQA with small n_kv_heads (e.g., 4 or 8) caps head-parallelism width, while Striped Attention's permuted layout complicates packed variable-length documents (cu_seqlens) compared to contiguous Zig-Zag Ring Attention."
sources:
  - title: "Striped Attention: Faster Ring Attention for Causal Transformers"
    url: "https://arxiv.org/abs/2311.09431"
    kind: paper
  - title: "LoongTrain: Efficient Training of Long-Sequence LLMs with Head-Context Parallelism"
    url: "https://arxiv.org/abs/2406.18485"
    kind: paper
---

## Problem & Motivation

Vanilla Ring Attention shards a causal sequence of length `S` into `P` contiguous chunks across GPUs. Because causal attention is **lower-triangular**, rank `0` computes almost zero unmasked attention pairs on remote KV blocks from ranks `1..P-1`, while rank `P-1` computes dense full-block attention against *every* past rank! Every ring step waits on the slowest GPU, wasting nearly **half** of total cluster compute.

At the same time, **Ulysses CP** (head-parallel `All-to-All`) hits a hard wall under Grouped-Query Attention (`GQA`) where `n_kv_heads <= 8`, and flat multi-node Ring Attention stalls when inter-node KV transfers are slower than a single local attention step. **Striped Attention** fixes causal load imbalance via interleaved token permutation, and **LoongTrain** composes hierarchical 2D Head-Context + Double-Ring parallelism to keep multi-node fabrics busy up to 1M+ tokens.

## Mechanism & Clean-Room Architecture

1. **Striped Token Permutation:** Instead of giving rank `r` contiguous positions `[r*(S/P), (r+1)*(S/P))`, assign every rank the strided positions `{r, r + P, r + 2P, ..., r + (S/P - 1)P}` *before* entering the Transformer stack (keeping `position_ids` attached!). Every rank now owns an identical mix of early, mid, and late positions. During ring step `step`, rank `r` attends to KV block from rank `src`:
   - If `r >= src`: token `i` on rank `r` is always at a *later* position than token `i` on rank `src` → exact **lower-triangular including diagonal** (`is_causal=True`).
   - If `r < src`: token `i` on rank `r` is strictly *earlier* than token `i` on rank `src` → **strictly lower-triangular excluding diagonal** (shift `k, v` by 1 token, or apply a 1-offset causal mask).
2. **LoongTrain 2D Head-Context Parallelism & Double-Ring:** Arrange `CP = H_p * C_p` GPUs into a 2D mesh:
   - **Inner group (`NVLink`):** High-bandwidth Ulysses head-parallelism or fast inner KV ring window.
   - **Outer group (`IB/RoCEv2`):** Slow inter-node outer ring rotating KV *windows* only once per complete inner-ring computation! Because the inner ring executes `C_inner` attention blocks for every outer KV transfer, slow inter-node traffic is completely overlapped.

```python
def stripe_permute_tokens(x: torch.Tensor, pos_ids: torch.Tensor, cp_rank: int, cp_size: int):
    """Interleave sequence tokens into causal-balanced stripes across CP ranks."""
    # x: [B, S_total, D], pos_ids: [B, S_total]
    # Strided slice: rank r takes indices r, r + cp_size, r + 2*cp_size, ...
    x_local = x[:, cp_rank::cp_size, :].contiguous()
    pos_local = pos_ids[:, cp_rank::cp_size].contiguous()
    return x_local, pos_local

def striped_ring_step_mask_rule(q_rank: int, kv_rank: int, k_stripe: torch.Tensor, v_stripe: torch.Tensor):
    """Adjust K/V stripe alignment so standard is_causal=True stays exact."""
    if q_rank >= kv_rank:
        # Local position of q[i] is >= local position of kv[i] at same stripe slot i
        return k_stripe, v_stripe, True
    else:
        # q[i] occurs strictly BEFORE kv[i]; shift kv right by 1 slot (drop last, pad first/mask row 0)
        k_shifted = torch.cat([torch.zeros_like(k_stripe[:, :1]), k_stripe[:, :-1]], dim=1)
        v_shifted = torch.cat([torch.zeros_like(v_stripe[:, :1]), v_stripe[:, :-1]], dim=1)
        # Note: row 0 must mask slot 0 (use explicit block mask / FlexAttention in production)
        return k_shifted, v_shifted, True
```

*(Note: in production, un-permute only right before computing sequential cross-entropy loss if loss expects contiguous ordering—or compute per-token CE directly on the striped positions and reduce across `cp_group`!)*

## Practitioner Gotchas & Code-vs-Paper Divergences

- **RoPE Position Bug:** Applying RoPE using local indices `0..S/P - 1` instead of the true permuted `pos_ids = r, r+P, ...` silently destroys language modeling without throwing any shape error! Always pass original global `position_ids` into RoPE.
- **Row-0 Leakage on `q_rank < kv_rank`:** Shifting `K, V` right by 1 slot with a dummy zero still lets query slot `0` attend to the padded slot `0` unless masked out (or skipped via LSE weighting). Production Triton/CUDA kernels handle this via a strict `i > j` mask rather than dummy padding.
- **Packed Documents (`cu_seqlens`) Friction:** Striping across concatenated documents mixes documents inside every rank's contiguous buffer, making simple `cu_seqlens` varlen slicing unusable without per-token document-ID masks (`flex-attention-and-regional-compile`). For packed corpora, Zig-Zag Ring Attention (`context-parallelism-ring-ulysses`) is simpler to implement.
- **GQA Divisibility:** LoongTrain's head-parallel axis still requires `n_kv_heads % h_p == 0` (unless replicating KV heads, which adds bandwidth overhead).
- **Short Sequences:** Token permutation adds a small contiguous-copy kernel overhead and zero FLOP benefit for short sequences (`<= 8K`).

## Knobs & Hyperparameters

| Knob | Typical Range | Effect & Tuning Rule |
|---|---|---|
| `cp_layout` | `striped` vs `zigzag` | Use `striped` for fixed-length/unpacked sequences or sliding windows; prefer `zigzag` for packed `cu_seqlens`. |
| `cp_inner` (`NVLink`) | `4 – 8` | Match intra-node NVLink GPU count so inner ring / head-parallel `All-to-All` stays local. |
| `cp_outer` (`IB`) | `2 – 16` | Scale only when `S` is long enough that `inner_compute_time >= outer_kv_send_time`. |
| `head_parallel_size` | `<= n_kv_heads` | Never exceed `n_kv_heads` without explicit KV replication. |
| `cp_fp8_kv` | `bf16` (default) | Casting ring-transferred K/V to FP8 cuts inter-node bandwidth by 2×; verify long-context loss first. |

## 100-Step Smoke Test

1. Compare forward logits and input/weight gradients on a single causal sequence (`S = 4096`) between `CP=1` and `CP=4` Striped Attention using exact FP32 math; confirm `max_abs_diff < 1e-4` (catches off-by-one shift and RoPE index bugs immediately!).
2. Verify all `CP` ranks exhibit `< 5%` variance in CUDA kernel execution time per step (proves causal load balance succeeded).
3. Test with a sliding-window or document-boundary mask if your pre-training mix uses either.

## When NOT to Use

- Do **not** use for standard `4K–8K` pre-training where sequences fit on a single GPU with FlashAttention + selective checkpointing.
- Avoid Striped Attention if your workload relies heavily on tight `cu_seqlens` packed documents unless you pair it with document-ID-aware `FlexAttention` masks.
