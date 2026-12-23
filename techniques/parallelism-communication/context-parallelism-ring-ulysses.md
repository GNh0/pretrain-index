---
id: context-parallelism-ring-ulysses
name: Context Parallelism (Ring Attention & DeepSpeed Ulysses)
hardware_backends: [cuda-ampere-ada]
category: parallelism-communication
modalities:
  - text
  - video
  - multimodal
era: 2023
summary: "Shards ultra-long sequences (32K-1M+ tokens) across GPUs so attention activations fit in HBM, either by rotating KV blocks around a ring overlapped with FlashAttention (Ring Attention) or transposing sequence-to-head sharding via All-to-All (Ulysses / USP hybrid)."
optimizes:
  - systems-throughput
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Ring Attention
  - DeepSpeed Ulysses
  - USP Hybrid CP
  - Zig-Zag Ring Attention
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: distributed-kernel
symptoms_addressed:
  - oom-activation-memory
  - long-context-degradation
  - low-mfu
edges:
  requires:
    - flash-attention-training-backward
  synergizes_with:
    - rope-and-context-extension
    - tensor-sequence-parallelism
    - zero-fsdp-sharding
  conflicts_with: []
  evolved_from:
    - tensor-sequence-parallelism
observations:
  - source_label: "Ring Attention with Blockwise Transformers (Liu et al., ICLR 2024)"
    date: "2023-10"
    scale:
      seq_len: 1048576
      precision: "bf16"
    outcome: positive
    metric: "max_sequence_length_and_overlap"
    delta: "Scaled exact causal attention linearly with device count up to >1M tokens with zero approximation by overlapping P2P KV ring transfers with blockwise FlashAttention"
    notes: "Naive contiguous sequence chunking creates 2x causal load imbalance (rank 0 attends only to itself while rank P-1 attends to everything); Zig-Zag / striped token assignment restores perfect load balance."
    source_url: "https://arxiv.org/abs/2310.01889"
    locator: "Section 3-4, Figure 1-2"
  - source_label: "DeepSpeed Ulysses (Jacobs et al., Microsoft)"
    date: "2024-07"
    scale:
      seq_len: 1048576
      precision: "bf16"
    outcome: positive
    metric: "communication_volume_and_throughput"
    delta: "Reduced per-rank attention communication volume to O(S*d / P) via two All-to-All head/sequence transposes, outperforming Ring Attention when n_kv_heads >= CP_degree"
    notes: "Limited by CP_degree <= n_kv_heads (unless replicating KV heads); modern frontier runs (Llama 3, USP) combine Ulysses intra-node with Ring inter-node."
    source_url: "https://doi.org/10.1145/3662158.3662806"
    locator: "Section 3-5"
sources:
  - title: "Ring Attention with Blockwise Transformers for Near-Infinite Context"
    url: "https://arxiv.org/abs/2310.01889"
    kind: paper
  - title: "System Optimizations for Enabling Training of Extreme Long Sequence Transformer Models (DeepSpeed Ulysses)"
    url: "https://doi.org/10.1145/3662158.3662806"
    kind: paper
---

## Mechanism

At `128K–1M` context lengths, even with `tensor-sequence-parallelism` and `selective-activation-checkpointing`, a single sequence's activations overflow GPU HBM. Context Parallelism (CP) partitions every layer's activations along sequence length `S` across `P` GPUs, requiring communication **only inside attention**:

- **Ring Attention (KV-passing):** Each GPU holds `S/P` queries permanently and passes its `S/P` KV shard around a P2P ring (`P - 1` hops), accumulating exact online FlashAttention softmax log-sum-exp stats while overlapping `send/recv` with the current block's FlashAttention GEMM. **Critical fix — Zig-Zag sharding:** For causal masking, give rank `r` both early chunk `r` and mirror late chunk `(2P - 1 - r)` so every rank computes the exact same number of unmasked attention FLOPs!
- **DeepSpeed Ulysses (All-to-All):** Performs an `All-to-All` before attention that converts `[S/P, H]` → `[S, H/P]`, runs completely standard local FlashAttention over the full sequence on `H/P` heads, then runs a second `All-to-All` back to `[S/P, H]`.

## Minimal Clean-Room Pseudocode

```python
# Zig-Zag causal token index assignment for CP degree P (eliminates 2x causal straggler!)
def zigzag_chunks(seq_len: int, cp_size: int, cp_rank: int):
    # Split sequence into 2*P equal chunks; rank r gets chunk r and mirror chunk (2*P - 1 - r)
    chunk = seq_len // (2 * cp_size)
    first = slice(cp_rank * chunk, (cp_rank + 1) * chunk)
    second = slice((2 * cp_size - 1 - cp_rank) * chunk, (2 * cp_size - cp_rank) * chunk)
    return first, second
```

## Hyperparameter Knobs & Safe Defaults

- **Rule of thumb (Ulysses vs Ring vs Hybrid USP):**
  - If `CP <= n_kv_heads` inside an NVLink node: **Ulysses** wins (lower total communication volume and works seamlessly with any stock FlashAttention-3 / custom mask!).
  - If `CP > n_kv_heads` (e.g., `GQA-8` with `CP = 16` across nodes): use **Zig-Zag Ring Attention** (or **Hybrid USP**: Ulysses inside the node, Ring across nodes).
- **Document packing + CP:** Ensure RoPE position IDs and intra-document `cu_seqlens` masks are sliced/tracked accurately across CP chunks (e.g., Llama 3's CP All-Gather with varlen FlashAttention).

## 100-Step Smoke Test

- Run 1 forward+backward step at `CP = 4` vs `CP = 1` on identical `S = 16K` input in FP32/BF16: output logits and parameter gradients must match within `< 1e-3` (catches Zig-Zag causal mask bugs and online log-sum-exp sign errors immediately!).

## Tradeoffs, Failure Modes & Scale Behavior

- Ring Attention is compute-overlapped only when `S / P` is large enough (`>= 4K–8K` tokens/GPU) that FlashAttention time exceeds P2P KV transfer time; using `CP = 8` on short `4K` sequences degrades MFU severely.
