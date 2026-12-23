---
id: pipeline-parallelism-1f1b-interleaved
name: "Classic Pipeline Parallelism (GPipe, 1F1B & Interleaved Virtual Stages)"
hardware_backends: [cuda-multi-node]
category: parallelism-communication
modalities:
  - modality-agnostic
era: 2019
summary: "Partitions sequential Transformer layers across pipeline ranks and schedules micro-batches using fill-drain (GPipe), steady-state One-Forward-One-Backward (1F1B) to bound activation memory to PP micro-batches, or Interleaved 1F1B with v virtual stages per rank to shrink the pipeline bubble by v× at the cost of v× more P2P traffic."
optimizes:
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - GPipe
  - 1F1B
  - PipeDream-Flush
  - Interleaved 1F1B
  - Virtual Pipeline Parallelism
  - VPP
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: large-scale-only
trades_off:
  - stability
blast_radius: distributed-kernel
symptoms_addressed:
  - oom-activation-memory
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - tensor-sequence-parallelism
    - zero-fsdp-sharding
    - selective-activation-checkpointing
    - 5d-parallelism-topology-mapping
  conflicts_with:
    - pipeline-parallelism-zero-bubble-dualpipe
  evolved_from: []
observations:
  - source_label: "GPipe (Huang et al., Google, 2018)"
    date: "2018-11"
    scale:
      params_total: "557M AmoebaNet / 6B Transformer"
      precision: "fp32/bf16"
    outcome: positive
    metric: "memory_scaling_and_speedup"
    delta: "Enabled training multi-billion-parameter models exceeding single-accelerator HBM via micro-batch fill-drain scheduling and stage-boundary rematerialization"
    notes: "Fill-drain schedule leaves significant startup/cooldown idle bubbles and retains activations for all M micro-batches unless recomputed."
    source_url: "https://arxiv.org/abs/1811.06965"
    locator: "Section 2-3, Table 1-2"
  - source_label: "PipeDream (Harlap et al., 2018 / SOSP 2019)"
    date: "2018-06"
    scale:
      params_total: "Multi-GPU vision & NLP models"
      precision: "fp32"
    outcome: positive
    metric: "steady_state_bubble_reduction"
    delta: "Introduced One-Forward-One-Backward (1F1B) interleaving to keep pipeline workers continuously utilized instead of blocking on fill-drain barriers"
    notes: "Original PipeDream used asynchronous weight stashing; modern LLM stacks use synchronous PipeDream-Flush 1F1B semantics to match single-GPU optimization exactly."
    source_url: "https://arxiv.org/abs/1806.03377"
    locator: "Section 3, Figure 3-4"
  - source_label: "Megatron-LM (Narayanan et al., NVIDIA, SC 2021)"
    date: "2021-04"
    scale:
      params_total: "Up to 1T params (up to 3,072 A100 GPUs)"
      precision: "fp16/fp32"
    outcome: positive
    metric: "pipeline_bubble_fraction"
    delta: "Interleaved 1F1B with v virtual stages per rank reduced the theoretical pipeline bubble fraction by v× while increasing P2P activation communication volume by v×"
    notes: "Requires the number of micro-batches per step to be a multiple of the pipeline-parallel size PP; paired with non-interleaved 1F1B activation bounds."
    source_url: "https://arxiv.org/abs/2104.04473"
    locator: "Section 2.2, Figure 3-4, Table 1"
assumptions:
  relies_on:
    - "Balanced per-stage compute latency across pipeline ranks (homogeneous GPUs and symmetric layer cost)"
    - "Micro-batch count M >= PP (and M % PP == 0 for Interleaved 1F1B)"
    - "Predominantly sequential feed-forward layer graph with minimal long-range cross-stage skip connections"
  why_it_stalled: "Treating backward (dL/dx + dL/dW) as an atomic block forces an irreducible (PP - 1) idle bubble floor even with virtual stages, and high virtual-stage counts inflate P2P activation sends over inter-node links; superseded at the frontier by Zero-Bubble B/W splitting and bidirectional DualPipe."
sources:
  - title: "GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism"
    url: "https://arxiv.org/abs/1811.06965"
    kind: paper
  - title: "PipeDream: Fast and Efficient Pipeline Parallel DNN Training"
    url: "https://arxiv.org/abs/1806.03377"
    kind: paper
  - title: "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM"
    url: "https://arxiv.org/abs/2104.04473"
    kind: paper
---

## Problem & Motivation

When a model grows beyond a single node's NVLink domain, replicating Tensor Parallelism (`TP`) across slow inter-node InfiniBand or RoCEv2 links collapses Matrix-FLOP Utilization (MFU) because every Transformer block executes multiple blocking `All-Reduce` or `All-Gather`/`Reduce-Scatter` collectives. Pipeline Parallelism (`PP`) solves this by cutting the model *vertically* across layers so only one activation tensor (and its input gradient) crosses the inter-node boundary per micro-batch—orders of magnitude less bandwidth than TP.

However, naive layer splitting leaves all but one stage idle at any moment. Batching into `M` micro-batches unlocks concurrency across stages, leading to the three classic synchronous schedules: **GPipe**, **1F1B**, and **Interleaved 1F1B**.

## Mechanism & Clean-Room Architecture

Given `PP = p` pipeline ranks, `M = m` micro-batches per global step, and `t_f, t_b` forward/backward durations:

1. **GPipe (Fill-Drain):** Every rank runs all `m` forwards, then all `m` backwards.
   - Bubble fraction: `(p - 1) / (m + p - 1)`.
   - Peak activations in flight on stage 0: `m` micro-batches (unbounded as `m` grows unless paired with full activation checkpointing).
2. **Synchronous 1F1B (PipeDream-Flush):** Stage `r` executes `p - r - 1` warmup forwards, then alternates strictly one backward and one forward (`1F1B`) in steady state, and finishes with `p - r - 1` cooldown backwards.
   - Same bubble fraction `(p - 1) / (m + p - 1)` as GPipe.
   - Peak activations in flight on stage 0 drops from `m` to **`p`** micro-batches—making large `m` memory-safe!
3. **Interleaved 1F1B (Virtual Stages, `v` chunks/rank):** Instead of assigning a contiguous slice of `L / p` layers to rank `r`, assign `v` non-contiguous chunks of `L / (p * v)` layers each (e.g., for `p = 2, v = 2`, rank 0 holds chunks `[0, 2]` and rank 1 holds `[1, 3]`).
   - Bubble fraction shrinks by `v×`: `(p - 1) / (v * m + p - 1)`.
   - **Tradeoff:** Point-to-point activation sends/receives increase by **`v×`**, and stage 0 peak memory slightly grows by a factor `(1 + (p - 1) / (p * v))` unless overlapped carefully.

```python
def schedule_1f1b(stage_id: int, pp_size: int, num_microbatches: int, step_fns):
    """Clean-room synchronous 1F1B pipeline schedule for a single rank."""
    is_last = stage_id == pp_size - 1
    warmup = min(pp_size - stage_id - 1, num_microbatches)
    remaining = num_microbatches - warmup
    saved_inputs, saved_outputs = [], []

    # 1. Warmup phase: fill the pipeline with forward micro-batches
    for mb in range(warmup):
        inp = step_fns.recv_forward(stage_id)
        out = step_fns.forward(inp, mb)
        step_fns.send_forward(out, stage_id)
        saved_inputs.append(inp)
        saved_outputs.append(out)

    # 2. Steady-state phase: 1 Forward followed by 1 Backward
    for mb in range(remaining):
        inp = step_fns.recv_forward(stage_id)
        out = step_fns.forward(inp, warmup + mb)
        saved_inputs.append(inp)
        saved_outputs.append(out)

        if is_last:
            # Last stage computes loss directly (no downstream send_forward / recv_backward)
            grad_out = step_fns.compute_loss_grad(out, warmup + mb)
        else:
            # Overlap send_forward with recv_backward via batched P2P ops in production
            grad_out = step_fns.send_forward_recv_backward(out, stage_id)
        b_inp = saved_inputs.pop(0)
        b_out = saved_outputs.pop(0)
        grad_in = step_fns.backward(b_inp, b_out, grad_out)
        step_fns.send_backward(grad_in, stage_id)

    # 3. Cooldown phase: drain remaining backwards (warmup == 0 on last stage)
    for _ in range(warmup):
        grad_out = step_fns.recv_backward(stage_id)
        b_inp = saved_inputs.pop(0)
        b_out = saved_outputs.pop(0)
        grad_in = step_fns.backward(b_inp, b_out, grad_out)
        step_fns.send_backward(grad_in, stage_id)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Endpoint Imbalance (Embeddings & `lm_head`):** Paper bubble formulas assume identical compute across all `p` stages. In real LLMs with large vocabularies (`V = 128K+`), stage 0 (embeddings) and stage `p - 1` (`lm_head` + cross-entropy) carry heavy extra FLOPs and HBM. Production recipes routinely assign *fewer* Transformer blocks to the first and last stages (or treat embeddings/`lm_head` as standalone virtual stages / flexible layer splits).
- **Batched P2P Deadlocks:** Naive sequential `dist.send` followed by `dist.recv` deadlocks instantly under NCCL. Always use `dist.batch_isend_irecv` with matching peer order, and pair opposite directions carefully on odd/even ranks.
- **Tied Embeddings Across Stages:** If `wte` and `lm_head` are tied, stage 0 and stage `p - 1` must execute an explicit gradient `All-Reduce` across the tiny 2-rank `(0, p-1)` embedding group after cooldown; forgetting this silently trains two diverged embedding matrices.
- **Silent Packing Metadata Drop:** Under `PP > 2`, sequence-packing metadata (`cu_seqlens`, `max_seqlen`, `position_ids`) is frequently lost on intermediate stages if the pipeline runtime only forwards the hidden-state tensor `x`. Always explicitly pass or broadcast varlen metadata to every stage.
- **Global Gradient Clipping & Loss Reporting:** Only the last stage computes CE loss; `grad_norm` must sum squared norms across *all* PP ranks before taking `sqrt` and scaling updates—otherwise each stage clips independently and breaks optimization parity with `PP = 1`.

## Knobs & Hyperparameters

| Knob | Typical Range | Effect & Tuning Rule |
|---|---|---|
| `pp_size` (`p`) | `2 – 16` | Keep smallest `p` needed to fit model + optimizer + activations once `TP` and `FSDP` are configured. |
| `num_microbatches` (`m`) | `>= 4 * p` | Bubble scales as `(p-1)/(m+p-1)`; target `m >= 4p` (or `>= 2p` with `v >= 2`). |
| `virtual_pp_size` (`v`) | `1, 2, 4, 8` | Higher `v` shrinks bubbles `v×` but multiplies P2P sends `v×`; requires `m % p == 0`. |
| `stage_layer_splits` | Uneven endpoints | Reduce layers on stage `0` and `p-1` by 1–2 blocks when `V >= 64K` to balance `lm_head` FLOPs. |
| `overlap_p2p_comm` | `True` (batched) | Hide P2P activation latency behind forward/backward compute on non-contiguous schedules. |

## 100-Step Smoke Test

1. Run a 4-layer (or 8-layer) toy model with `PP=1`, `PP=2 (1F1B)`, and `PP=2, v=2 (Interleaved 1F1B)` using identical micro-batches and deterministic RNG.
2. Assert exact loss match (`< 1e-4` FP32) and identical global `grad_norm` across steps 1–20 (verifies tied-embedding sync, token-sum scaling, and global clipping).
3. Capture a 3-step `torch.profiler` trace and measure actual bubble time (`idle / step_time`) against `(p - 1) / (v * m + p - 1)`; >10% excess gap signals endpoint layer imbalance or unoverlapped P2P stalls.

## When NOT to Use

- Do **not** enable `PP` when your model fits comfortably across nodes using `FSDP2` + intra-node `TP` (`<= ~16B–30B` dense on modern 80GB–192GB HBM GPUs)—`FSDP2` avoids bubble overhead and endpoint balancing altogether.
- Do **not** use Interleaved 1F1B when inter-node bandwidth is saturated by tiny hidden dims or huge sequence lengths where `v×` P2P latency exceeds the bubble saved.
- On `100B+` MoE runs with heavy `All-to-All` dispatch, prefer `pipeline-parallelism-zero-bubble-dualpipe` over classic 1F1B to overlap MoE collectives inside bidirectional cells.
