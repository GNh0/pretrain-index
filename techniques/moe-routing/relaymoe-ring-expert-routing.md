---
id: relaymoe-ring-expert-routing
name: "RelayMoE (Ring-Based Memory-Efficient Expert Routing)"
hardware_backends: [cuda-ampere-ada]
category: moe-routing
modalities:
  - text
era: 2026
summary: "Replaces single-shot top-k-expanded all-to-all dispatch buffers in distributed MoE training with a ring-based execution model that adaptively circulates experts or tokens based on communication volume, overlapping transfers with per-hop recomputation during backward."
optimizes:
  - systems-throughput
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - RelayMoE
  - Ring Expert Routing
secondary_categories:
  - parallelism-communication
scale_regimes:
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
    - expert-parallelism-deepep
    - moe-fine-grained-comm-overlap-comet
    - dropless-moe-megablocks
  conflicts_with: []
  evolved_from:
    - expert-parallelism-deepep
    - dropless-moe-megablocks
observations:
  - source_label: "Memory-Efficient Expert Routing for Distributed MoE Training (Tarafder et al., 2026)"
    date: "2026-10"
    scale:
      params_total: "30B-57B production MoE models"
      precision: "bf16"
    outcome: positive
    metric: "throughput_and_max_seq_len"
    delta: "2x avg single-layer speedup vs Megatron-LM; under iso-memory budget, up to 2.02x full-model training throughput and up to 2.85x longer trainable sequence length"
    notes: "Adaptively chooses between circulating expert weights or tokens based on communication volume and recomputes/releases MoE intermediates per ring hop."
    source_url: "https://arxiv.org/abs/2610.07333"
    locator: "Abstract, submitted 2026-10-05"
assumptions:
  relies_on:
    - "Peak activation memory in high-top-k, many-expert MoEs is dominated by top-k-expanded dispatch and intermediate FFN buffers rather than attention."
    - "Ring-based hop transfers can be overlapped cleanly with local GEMM execution on fast GPU interconnects."
  why_it_stalled: "Published October 2026; native integration into mainstream training frameworks (Megatron-Core, TorchTitan) is still emerging."
sources:
  - title: "Memory-Efficient Expert Routing for Distributed MoE Training"
    url: "https://arxiv.org/abs/2610.07333"
    kind: paper
---

## Mechanism

As Mixture-of-Experts (MoE) architectures scale to hundreds of fine-grained experts and higher `top-k` routing values, peak GPU memory is often dominated by the **MoE dispatch pipeline** rather than attention: standard all-to-all dispatchers materialize the entire `top-k`-expanded token buffer and every intermediate expert activation across all tokens simultaneously.

**RelayMoE** replaces this monolithic all-to-all step with a **ring-based execution model** across expert-parallel (EP) ranks:

1. **Adaptive expert-vs-token circulation:** Depending on which payload has smaller communication volume (determined by token count, sequence length, `top-k`, and expert parameter size), RelayMoE circulates either **expert weights** or **routed tokens** sequentially around a logical ring, executing local GEMMs at each hop and accumulating weighted outputs into the original token slots.
2. **Elimination of full `top-k`-expanded buffers:** At any given ring hop, a GPU holds only the slice of tokens/experts arriving from its immediate predecessor while sending its previous slice to its successor—bounding peak dispatch memory by a single hop rather than the global `top-k`-expanded tensor.
3. **Per-hop backward recomputation:** During backpropagation, each ring hop reconstructs only the local expert intermediates for that hop, computes gradients, and immediately frees the intermediates before advancing. Freed HBM can then be spent on **longer sequences**, **larger micro-batches**, or **keeping more attention activations** without recomputing attention.

## Minimal Clean-Room Pseudocode

```python
import torch

def relay_moe_ring_token_mode_sim(
    tokens_by_rank: list[torch.Tensor],   # R ranks, each [N_local, D]
    topk_idx_by_rank: list[torch.Tensor], # R ranks, each [N_local, K] global expert id
    topk_w_by_rank: list[torch.Tensor],   # R ranks, each [N_local, K]
    experts_fn,                           # experts_fn(rank, local_e, x) -> y
    experts_per_rank: int,
) -> list[torch.Tensor]:
    """Conceptual RelayMoE ring simulation (token-circulation mode).

    Each hop processes only one rank's token shard against local experts,
    avoiding global top-k-expanded dispatch buffers across the full EP group.
    """
    R = len(tokens_by_rank)
    outs = [torch.zeros_like(t) for t in tokens_by_rank]
    # Circulate token shards around the ring in R hops (overlap send/recv in NCCL)
    for hop in range(R):
        for dst_rank in range(R):
            src_rank = (dst_rank - hop) % R
            x = tokens_by_rank[src_rank]
            idx = topk_idx_by_rank[src_rank]
            w = topk_w_by_rank[src_rank]
            e_lo = dst_rank * experts_per_rank
            e_hi = e_lo + experts_per_rank
            # Process only assignments mapped to dst_rank's local experts
            shard_out = torch.zeros_like(x)
            for local_e in range(experts_per_rank):
                mask = idx == (e_lo + local_e)
                tok_pos, k_pos = mask.nonzero(as_tuple=True)
                if tok_pos.numel() == 0:
                    continue
                y = experts_fn(dst_rank, local_e, x[tok_pos])
                shard_out.index_add_(0, tok_pos, y * w[tok_pos, k_pos].unsqueeze(-1))
            # Return partial sum to src_rank (pipelined along ring in production)
            outs[src_rank] = outs[src_rank] + shard_out
    return outs
```

## Hyperparameter Knobs & Safe Defaults

- **Circulation mode selector:** Compare byte volume of circulating local expert weights vs routed token shards (`sum(E_local * P_expert)` vs `N_local * D`); pick whichever minimizes per-hop bandwidth.
- **Recomputation allocation:** Enable per-hop MoE backward recomputation first, then reinvest the freed HBM into disabling selective attention recomputation or extending sequence length.

## 100-Step Smoke Test

- Verify exact numerical equivalence between `relay_moe_ring_token_mode_sim` and a naive monolithic MoE forward+backward across random `top-k` routing indices (`max |diff| < 1e-5` in FP32).
- Measure peak allocated HBM in a single MoE layer as `top-k` increases from `2` to `8`: confirm peak dispatch memory scales with per-hop shard size instead of growing linearly with `top-k`.

## Tradeoffs, Failure Modes & Scale Behavior

- **Latency vs memory:** With very small EP groups or tiny token batches, single-shot all-to-all can have lower collective startup latency than `R` ring hops; RelayMoE shines at large **30B–57B+ production MoEs** with high `top-k` and long contexts.
- **Interconnect sensitivity:** Overlapping ring send/recv with GEMM requires balanced compute-to-bandwidth per hop; severe expert load imbalance can stall ring lockstep progression unless paired with load balancing.
