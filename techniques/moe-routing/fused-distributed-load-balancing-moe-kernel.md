---
id: fused-distributed-load-balancing-moe-kernel
name: "Fused Distributed Load Balancing in Mega MoE"
category: moe-routing
modalities: [text]
era: 2026
summary: "Place excess token assignments on local helpers after expert selection. Prime overlaps temporary expert replication with native work and gathers partial weight gradients at the owner."
optimizes: [systems-throughput]
evidence_tier: T2_single_ablation
hardware_backends: [cuda-hopper-blackwell, cuda-multi-node]
scale_regimes: [frontier]
blast_radius: distributed-kernel
symptoms_addressed: [low-mfu]
scaling_verdict: regime-dependent
edges:
  requires: []
  synergizes_with:
    - dropless-moe-megablocks
    - aux-loss-free-moe-balancing
    - expert-parallelism-deepep
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: Prime Mega MoE routing replay
    date: "2026-12"
    scale:
      hardware: "8 H200 GPUs, EP 8"
      precision: BF16
      batch_tokens: "32,768 per GPU"
    outcome: positive
    metric: layer_forward_backward_speedup
    delta: "1.20× mean and 1.64× on the most skewed layers versus Mega MoE."
    notes: "Replay of per-expert counts from 12 micro-steps across 43 DeepSeek-V4-Flash SFT layers. Kernel timings only."
    source_url: https://www.primeintellect.ai/blog/fused-load-balancing-mega-moe
    locator: "Benchmarks → On Real DeepSeek-V4 Routing"
  - source_label: Prime Mega MoE multi-node layer benchmark
    date: "2026-12"
    scale:
      hardware: "H200, 2 or 4 nodes, 400 Gb/s InfiniBand"
      precision: BF16
      batch_tokens: "65,536 per GPU"
    outcome: positive
    metric: layer_forward_backward_speedup
    delta: "1.41× at EP 16 and 1.48× at EP 32 versus balancing disabled."
    notes: "One layer with DeepSeek-V4-Flash routing. Same transport and kernels in both conditions."
    source_url: https://www.primeintellect.ai/blog/fused-load-balancing-mega-moe
    locator: "Benchmarks → To InfiniBand and Beyond"
sources:
  - title: "Fusing Distributed Load Balancing Inside Mega MoE Kernel"
    url: https://www.primeintellect.ai/blog/fused-load-balancing-mega-moe
    kind: blog
  - title: "MegaBlocks: Efficient Sparse Training with Mixture-of-Experts"
    url: https://arxiv.org/abs/2211.15841
    kind: paper
  - title: "DeepSeek DeepEP Repository"
    url: https://github.com/deepseek-ai/DeepEP
    kind: repository
---

## Mechanism

A router may choose reasonable experts while concentrating work on one rank. Prime changes where each assignment runs after selection. This complements router bias updates, dropless execution (MegaBlocks) and dispatch/combine primitives (DeepEP). Neither library is a stated dependency.

1. Each GPU shares expert counts through peer writes over NVLink. Each rank derives the same greedy plan, processing hot experts first and reserving home capacity for other local work. Spill ranges map to temporary slots on lightly loaded peers. Static slot shapes allow reuse across layers.
2. Dispatch warps push borrowed weights while native expert GEMMs run. The writer publishes a ready flag with release semantics. Helpers schedule native work first and read borrowed weights through separate TMA descriptors after readiness.
3. Helpers and owners accumulate partial weight gradients in FP32. A gather sums them in a fixed order at the owner. Prime reports bitwise agreement for outputs and input gradients. Check weight gradients separately for numerical agreement.
4. Across nodes, GPU-initiated InfiniBand transfers carry fixed-size token chunks between matching local rank indices. Results return along the same rails. Weight transfers stay on NVLink within a node.

## Minimal Clean-Room Pseudocode

This illustrates the spill phase for one node after reserving native rows. Each input range identifies an expert and its unassigned rows. Free capacity and slot counts are per rank. Fall back to the original plan if placement fails.

```python
def spill(ranges, capacity, slots):
    room, free = list(capacity), list(slots)
    plan = []
    for expert, start, end in ranges:
        while start < end:
            eligible = [r for r, n in enumerate(room) if n > 0 and free[r] > 0]
            if not eligible:
                return None
            rank = max(eligible, key=room.__getitem__)
            stop = min(end, start + room[rank])
            free[rank] -= 1
            plan.append((expert, start, stop, rank, free[rank]))
            room[rank] -= stop - start
            start = stop
    return plan
```

## Hyperparameter Knobs & Safe Defaults

Start with capacity just above the mean rank load. Budget foreign slots and receive buffers together, enforce device-side bounds and keep a no-spill path. Prime lists H200 with BF16 or blockwise FP8 and B200/B300 with MXFP8 or NVFP4. Its table specifies EP 8 locally and InfiniBand for EP 16/32 on H200 or EP 16+ on Blackwell.

## 100-Step Smoke Test

Replay identical routes with balancing on and off for 100 steps, alternating uniform and concentrated traffic. Verify each token-expert pair executes exactly once and no helper crosses nodes. Compare outputs and input gradients bitwise and weight gradients against an FP32 reference. Force slot exhaustion and verify fallback. Record peak rows, copy wait and slowest-rank time.

## Tradeoffs, Failure Modes & Scale Behavior

Small batches may finish native work before borrowed weights arrive. Balanced routes leave little work to redistribute. Stale ready flags risk reading the previous layer's weights. The frontier tag describes the source of routing traces. Neither replay establishes an end-to-end pre-training gain or use on INTELLECT-5-mini.
