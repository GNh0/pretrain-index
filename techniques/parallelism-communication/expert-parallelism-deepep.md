---
id: expert-parallelism-deepep
name: Expert Parallelism (EP), Dropless MoE & Low-Latency All-to-All (DeepEP)
hardware_backends: [cuda-hopper-blackwell, cuda-multi-node]
category: parallelism-communication
modalities:
  - text
  - multimodal
era: 2022
summary: "Shards MoE experts across GPUs (EP), eliminates token dropping via block-sparse grouped GEMMs (MegaBlocks), and overlaps intra-node NVLink + inter-node RDMA All-to-All token dispatch/combine using dedicated SM communication kernels (DeepEP)."
optimizes:
  - systems-throughput
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - DeepEP All-to-All
  - Expert Parallelism
  - DeepEP
  - Low-Latency All-to-All EP
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
  - moe-router-collapse
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - fused-distributed-load-balancing-moe-kernel
    - aux-loss-free-moe-balancing
    - pipeline-parallelism-zero-bubble-dualpipe
    - fp8-blockwise-training
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "MegaBlocks: Efficient Sparse Training with Mixture-of-Experts (Gale et al., Stanford/Databricks)"
    date: "2022-11"
    scale:
      params_total: "MoE up to 46B"
      precision: "bf16"
    outcome: positive
    metric: "throughput_and_zero_token_drop"
    delta: "Up to 40% faster than Tutel/capacity-factor MoE and 2.4x faster than Megatron dense baselines while dropping zero tokens via block-sparse grouped GEMMs"
    notes: "Removed the brittle capacity_factor hyperparameter that silently dropped tokens whenever load spiked."
    source_url: "https://arxiv.org/abs/2211.15841"
    locator: "Section 3-5, Figure 5-6"
  - source_label: "DeepSeek-V3 Technical Report & DeepEP (Node-Limited Routing + Cross-Node EP)"
    date: "2024-12"
    scale:
      params_total: "671B MoE (256 experts, EP=64 across 8 nodes of H800)"
      tokens: "14.8T"
      precision: "fp8"
    outcome: positive
    metric: "all_to_all_efficiency"
    delta: "Restricted each token to at most M=4 nodes (node-limited routing) and fused NVLink+IBGDA/RDMA dispatch/combine via 20 dedicated SMs, saturating both InfiniBand and NVLink simultaneously with zero token drops"
    notes: "Open-sourced in deepseek-ai/DeepEP; FP8 token dispatch halves All-to-All communication bytes."
    source_url: "https://arxiv.org/abs/2412.19437"
    locator: "Section 3.2.2, Section 2.1.2"
sources:
  - title: "MegaBlocks: Efficient Sparse Training with Mixture-of-Experts"
    url: "https://arxiv.org/abs/2211.15841"
    kind: paper
  - title: "DeepSeek-V3 Technical Report"
    url: "https://arxiv.org/abs/2412.19437"
    kind: report
  - title: "DeepSeek DeepEP Repository"
    url: "https://github.com/deepseek-ai/DeepEP"
    kind: repository
---

## Mechanism

Sparse MoEs scale total parameter capacity far beyond a single node's HBM, requiring **Expert Parallelism (EP)**—placing `E / EP` distinct experts on each rank and routing tokens across ranks via two `All-to-All` collectives per MoE layer (`dispatch` before expert FFNs, `combine` after).

Three systems primitives turned EP from a communication-choked bottleneck into >50% MFU frontier training:
1. **Dropless Grouped GEMM (MegaBlocks):** Instead of padding every expert to a fixed `capacity_factor` (which either wastes FLOPs on padding zeros or drops overflow tokens and hurts loss), sort tokens by assigned expert and run a single fused **Grouped GEMM** over variable-sized contiguous expert slices.
2. **Node-Limited Routing:** Constrain each token's `top-k` experts to reside on at most `M` physical nodes (e.g., `M = 4` out of `8` EP nodes in DeepSeek-V3), capping cross-node InfiniBand traffic while allowing free intra-node NVLink fan-out.
3. **FP8 Dispatch + SM-Split Overlap (DeepEP):** Quantize token activations to FP8 *before* `All-to-All` dispatch (halving wire traffic), allocate a small slice of SMs (`~20/132` on H800) to drive async IB/NVLink transfers, and overlap them with compute via `pipeline-parallelism-zero-bubble-dualpipe`.

## Minimal Clean-Room Pseudocode

```python
# Conceptual Dropless Token Permutation for Grouped GEMM (single-rank or post-All-to-All)
import torch

def permute_tokens_for_experts(x: torch.Tensor, topk_ids: torch.Tensor, num_experts: int):
    # x: [T, D], topk_ids: [T, K]
    flat_ids = topk_ids.reshape(-1)
    order = torch.argsort(flat_ids, stable=True)
    token_idx = order // topk_ids.size(1)
    permuted_x = x[token_idx]
    expert_counts = torch.bincount(flat_ids, minlength=num_experts)
    return permuted_x, expert_counts, order, token_idx
```

## Hyperparameter Knobs & Safe Defaults

- **Always prefer dropless (`capacity_factor = None` + Grouped GEMM)** over token-dropping MoE; token dropping causes silent gradient corruption and degrades coding/math reasoning.
- **FP8 dispatch / BF16 combine:** Dispatch in FP8 (`E4M3` + `1×128` scales) to halve bandwidth, but keep the weighted `combine` sum in BF16/FP32 to preserve routing precision.

## 100-Step Smoke Test

- Log `max_tokens_per_rank / mean_tokens_per_rank` across EP ranks every 10 steps: even with dropless Grouped GEMM, severe load skew stalls every rank waiting on the slowest expert rank; verify `aux-loss-free-moe-balancing` keeps EP skew `< 1.2×`.

## Tradeoffs, Failure Modes & Scale Behavior

- All-to-All latency is sensitive to stragglers and unbalanced routing; without `aux-loss-free-moe-balancing` or sequence-level balance guards, one hot expert causes immediate OOM on its hosting EP rank in dropless mode!
