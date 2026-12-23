---
id: tensor-sequence-parallelism
name: Tensor Parallelism (TP) & Sequence Parallelism (SP)
hardware_backends: [cuda-ampere-ada]
category: parallelism-communication
modalities:
  - modality-agnostic
era: 2019
summary: "Splits intra-layer MLP and Attention weight matrices across GPUs (Megatron-LM TP) and shards the remaining LayerNorm/RMSNorm and dropout activations along the sequence dimension (SP), cutting activation memory by TPx with zero extra communication."
optimizes:
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - Megatron TP
  - TP+SP
  - Column-Row Parallel Linear
scale_regimes:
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
    - grouped-query-attention
    - zero-fsdp-sharding
    - selective-activation-checkpointing
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Megatron-LM (Shoeybi et al., NVIDIA)"
    date: "2019-09"
    scale:
      params_total: "8.3B (512 V100 GPUs)"
      precision: "fp16"
    outcome: positive
    metric: "scaling_efficiency"
    delta: "Achieved 76% weak scaling efficiency at 512 GPUs using paired Column-Parallel + Row-Parallel splits requiring only 2 All-Reduces per Transformer block"
    notes: "Keep TP strictly inside high-bandwidth intra-node NVLink domains (TP <= 8) to avoid InfiniBand latency bottlenecks."
    source_url: "https://arxiv.org/abs/1909.08053"
    locator: "Section 3, Figure 3-4"
  - source_label: "Reducing Activation Recomputation in Large Transformer Models (Korthikanti et al., NVIDIA)"
    date: "2022-05"
    scale:
      params_total: "22B / 175B / 530B / 1T"
      precision: "bf16"
    outcome: positive
    metric: "activation_memory_and_throughput"
    delta: "Replacing TP's All-Reduce with Reduce-Scatter + All-Gather sharded non-TP activations (norms, residual adds, dropout) by TPx at identical communication volume, cutting total activation memory up to 5x when paired with selective recomputation"
    notes: "Zero communication overhead compared to vanilla TP because 1 All-Reduce == 1 Reduce-Scatter + 1 All-Gather."
    source_url: "https://arxiv.org/abs/2205.05198"
    locator: "Section 4, Table 1-2"
sources:
  - title: "Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism"
    url: "https://arxiv.org/abs/1909.08053"
    kind: paper
  - title: "Reducing Activation Recomputation in Large Transformer Models"
    url: "https://arxiv.org/abs/2205.05198"
    kind: paper
---

## Mechanism

Megatron Tensor Parallelism exploits the two-matrix structure of MLP and Attention blocks:
1. **Column-Parallel first matmul** (`W_up` / `W_gate` or `W_Q, W_K, W_V`): splits columns across `TP` GPUs so each rank computes an independent slice of hidden units or attention heads with **no communication** before the nonlinearity/SDPA.
2. **Row-Parallel second matmul** (`W_down` or `W_O`): splits rows across `TP` GPUs so each rank produces a partial sum, merged via a single collective.

**Why Sequence Parallelism (SP) is a strictly free upgrade:** In vanilla TP, `RMSNorm`, residual additions, and dropout remain replicated across all `TP` GPUs—wasting activation HBM. Because `All-Reduce = Reduce-Scatter + All-Gather`, SP simply splits that All-Reduce across the residual boundary: `Reduce-Scatter` along sequence dim `S` right after `W_O`/`W_down` → run `RMSNorm` + residual add on `S / TP` tokens per GPU → `All-Gather` right before the next Column-Parallel matmul. Communication bytes are mathematically identical, while activation memory shrinks by `TP×`!

## Minimal Clean-Room Pseudocode

```python
# Conceptual TP + SP Transformer block flow (per rank in tp_group of size T)
# x_sp: [B, S // T, D] (sharded along sequence dim)
x_norm = rmsnorm(x_sp)                  # Runs on 1/T sequence length!
x_full = all_gather_seq(x_norm)         # [B, S, D] (overlapped with GEMM chunks in async TP)
# Column-parallel QKV -> local heads SDPA -> Row-parallel W_O (partial sum)
attn_partial = row_parallel_o(local_sdpa(col_parallel_qkv(x_full)))
attn_sp = reduce_scatter_seq(attn_partial)  # [B, S // T, D]
x_sp = x_sp + attn_sp
```

## Hyperparameter Knobs & Safe Defaults

- **TP degree:** Keep `TP <= 8` (strictly inside a single NVLink node). Only exceed `TP=8` on NVL72 rack-scale NVLink fabrics (GB200).
- **Async TP (PyTorch / TransformerEngine):** Overlap the `All-Gather` / `Reduce-Scatter` collectives with tiled GEMM sub-chunks to hide ~70–90% of intra-node TP latency.
- **SP gradient sync detail (subtle bug!):** Because RMSNorm weights see only `S / TP` tokens on each TP rank under SP, you MUST All-Reduce RMSNorm weight gradients across the `TP` group before the optimizer step (otherwise RMSNorm weights diverge across TP ranks!).

## 100-Step Smoke Test

- Verify RMSNorm parameter checksums stay **bit-identical** across all `TP` ranks after step 10 (catches missing SP norm-grad All-Reduce bugs immediately), and verify `n_kv_heads % TP == 0` for `grouped-query-attention`.

## Tradeoffs, Failure Modes & Scale Behavior

- TP communication lies directly on the critical path of every layer (4 collectives per layer in forward+backward). At small hidden widths (`d_model < 2048`), GEMMs are too short to hide NVLink latency and TP hurts MFU; prefer pure FSDP below ~3B params.
