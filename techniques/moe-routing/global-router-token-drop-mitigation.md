---
id: global-router-token-drop-mitigation
name: Global Router Token-Drop Mitigation (EP AllGather Capacity Sync)
hardware_backends: [cuda-ampere-ada]
category: moe-routing
modalities:
  - text
  - multimodal
era: 2025
summary: "Inserts a lightweight `AllGather` across expert-parallel ranks before MoE dispatch to compute global token-to-expert routing statistics and capacity budgets, reducing micro-batch noise and token drops in large capacity-bounded MoE runs."
optimizes:
  - stability
  - sample-efficiency
evidence_tier: T3_production_adopted
aliases:
  - MiniMax Global Router
  - EP Global Capacity Sync
secondary_categories:
  - parallelism-communication
scale_regimes:
  - large
  - frontier
scaling_verdict: large-scale-only
trades_off:
  - systems-throughput
blast_radius: distributed-kernel
symptoms_addressed:
  - moe-router-collapse
  - loss-spike
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - expert-parallelism-deepep
    - global-batch-moe-load-balancing
    - lightning-attention-linear
  conflicts_with: []
  evolved_from:
    - moe-aux-load-balance-loss
observations:
  - source_label: "MiniMax-01: Scaling Foundation Models with Lightning Attention"
    date: "2025-01"
    scale:
      params_total: "456B"
      params_active: "45.9B"
      tokens: "11.4T"
      seq_len: 1048576
      precision: "bf16"
    outcome: positive
    metric: "token_drop_rate_and_training_stability"
    delta: "Added pre-dispatch AllGather across EP ranks to synchronize token counts for global token capacity allocation and routing balance, sharply reducing token drop rates on 456B MoE training with small per-GPU micro-batches"
    notes: "80 layers, d_model=6144, 32 experts top-2; trained up to 1M context (4M inference) with 11.4T text + 512B VL tokens."
    source_url: "https://arxiv.org/abs/2501.08313"
    locator: "Technical Report Overview / MoE Routing"
assumptions:
  relies_on:
    - "Capacity-bounded MoE routing with fixed expert buffer sizes (as opposed to fully dropless grouped GEMMs)."
    - "High-bandwidth intra-node/inter-node interconnect so syncing compact routing counts or indices adds negligible latency relative to expert GEMMs."
  why_it_stalled: "Standard local-rank routing estimates expert capacity and load strictly from the local micro-batch; when long-context training shrinks micro-batch size per GPU, local skew explodes and triggers heavy token dropping."
sources:
  - title: "MiniMax-01: Scaling Foundation Models with Lightning Attention"
    url: "https://arxiv.org/abs/2501.08313"
    kind: report
  - title: "MiniMax-AI/MiniMax-01"
    url: "https://github.com/MiniMax-AI/MiniMax-01"
    kind: repository
---

## Mechanism

Under long-context frontier pre-training (e.g., `128K–1M` sequence length), activation memory forces very small micro-batches per GPU. In a standard **capacity-bounded** MoE layer with local-rank routing, each rank only sees its own tiny micro-batch of tokens when computing expert counts and enforcing capacity limits `C = capacity_factor * (T_local * k / E)`. Because a single long document strongly clusters onto a handful of domain experts, **local routing variance spikes**, overflowing expert buffers and silently dropping high-value tokens.

**Global Router** inserts an extra `AllGather` collective across the expert-parallel (EP) group **before** token dispatch:

1. Each EP rank computes top-`k` routing decisions locally, producing compact routing metadata (expert indices / token counts).
2. An `AllGather` synchronizes these token-to-expert counts across the entire EP group (giving visibility into `T_global_ep = EP * T_local` tokens).
3. Capacity limits and GShard-style auxiliary balancing losses are evaluated against the **global** expert load distribution rather than noisy single-rank micro-batches.
4. Ranks dispatch tokens using globally smoothed slot assignments, smoothing cross-rank hotspots and sharply lowering token drop rates without abandoning static tensor shapes.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.distributed as dist

def global_router_capacity_plan(
    local_topk_idx: torch.Tensor,   # [T_local, k] integer expert IDs on this rank
    num_experts: int,
    ep_group: dist.ProcessGroup,
    capacity_factor: float = 1.25,
):
    ep_size = dist.get_world_size(ep_group)
    # Count local assignments per expert: [E]
    local_counts = torch.bincount(local_topk_idx.reshape(-1), minlength=num_experts).to(torch.int32)
    # Sync counts across EP ranks BEFORE dispatch
    gathered_counts = torch.empty((ep_size, num_experts), dtype=torch.int32, device=local_topk_idx.device)
    dist.all_gather_into_tensor(gathered_counts, local_counts, group=ep_group)

    global_counts = gathered_counts.sum(dim=0)  # [E]
    total_assignments = int(global_counts.sum().item())
    # Global per-expert capacity shared fairly across ranks via prefix offsets
    global_capacity = int(capacity_factor * total_assignments / num_experts)

    rank = dist.get_rank(ep_group)
    rank_offsets = torch.zeros_like(local_counts)
    if rank > 0:
        rank_offsets = gathered_counts[:rank].sum(dim=0)  # [E] starting slot for this rank

    # Keep only assignments whose global slot index falls within global_capacity
    remaining_cap = (global_capacity - rank_offsets).clamp(min=0)  # [E]
    return remaining_cap, global_counts
```

## Hyperparameter Knobs & Safe Defaults

- **`capacity_factor`:** Typically `1.1–1.25` once global syncing removes micro-batch skew (vs `1.5–2.0` needed for noisy local routing).
- **Collective granularity:** Sync compact `int32` `[E]` count histograms rather than full `[T, E]` float logit tensors to keep `AllGather` payload in the kilobyte range.
- **Complementary balance loss:** Pair with a mild GShard-style or global-batch auxiliary load balancing term (`global-batch-moe-load-balancing`) so global counts stay balanced over time.

## 100-Step Smoke Test

- Log `(dropped_tokens / total_token_assignments)` per MoE layer with and without the EP `AllGather` offset; verify drop rate stays low and smooth (e.g., `<1–2%`) even when local micro-batch size is set to `1` sequence.
- Measure `AllGather` latency via CUDA events; confirm it is tiny compared to the subsequent `AllToAll` token dispatch.
- On the last EP rank (`rank == ep_size - 1`), assert `(rank_offsets + local_counts == global_counts).all()` (verifying exact prefix sums across all EP ranks).

## Tradeoffs, Failure Modes & Scale Behavior

- **When dropless wins:** If your stack already runs variable-size grouped GEMMs (`dropless-moe-megablocks`, `expert-parallelism-deepep`) with dynamic buffer allocation, you eliminate token drops without fixed-capacity truncation—though global load awareness still helps balance compute across ranks.
- **Extra sync barrier:** The pre-dispatch `AllGather` adds one small collective barrier per MoE layer; on high-latency interconnects with many layers, overlap or fuse it carefully with metadata exchange.
- **Scale dependence:** Unnecessary on single-GPU or large-micro-batch `<10B` runs; most valuable at frontier scale (`100B+`) under long-context (`128K–1M`) memory pressure where `T_local` is small and biased toward single documents.
