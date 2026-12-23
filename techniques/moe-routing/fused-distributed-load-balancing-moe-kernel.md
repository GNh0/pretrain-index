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
step_overhead: low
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
  - source_label: INTELLECT-4 synthetic skew sweep
    scale:
      hardware: "Single node, EP 8"
      precision: "H200 BF16 and B300 MXFP8, respectively"
      batch_tokens: "16,384 per GPU"
    outcome: mixed
    metric: layer_forward_backward_speedup
    delta: "Balanced 0.99× / 0.99×, Zipf (s = 1.2) 1.36× / 1.35×, 80% hot 4.63× / 3.81×, 95% hot 5.26× / 4.40×."
    notes: "Peak-to-mean loads before balancing were 1.0×, 1.7×, 6.5× and 7.6×. Hot traffic targeted 16 experts on a single GPU."
    source_url: "https://www.primeintellect.ai/papers/intellect-4.pdf"
    locator: "Appendix F, Table 9 (p. 42)"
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
    source_url: "https://www.primeintellect.ai/papers/intellect-4.pdf"
    locator: "Appendix F, Results, replay paragraph immediately after Table 9 (p. 42)"
  - source_label: INTELLECT-4 Blackwell SFT load replay
    scale:
      hardware: "B300"
      precision: MXFP8
      batch_tokens: "65,536 per GPU"
    outcome: positive
    metric: layer_forward_backward_speedup
    delta: "1.22× mean on DeepSeek-V4-Flash SFT routing."
    source_url: "https://www.primeintellect.ai/papers/intellect-4.pdf"
    locator: "Appendix F, Results, replay paragraph immediately after Table 9 (p. 42)"
  - source_label: INTELLECT-4 production RL skew replay
    outcome: positive
    metric: moe_layer_speedup
    delta: "1.32× at the expert imbalance measured during RL."
    notes: "The report does not separately specify the hardware or token count for this replay."
    source_url: "https://www.primeintellect.ai/papers/intellect-4.pdf"
    locator: "Appendix F, Results, final sentence of replay paragraph after Table 9 (p. 42)"
  - source_label: Prime Mega MoE multi-node layer benchmark
    date: "2026-12"
    scale:
      hardware: "H200, 1, 2 or 4 nodes, 400 Gb/s InfiniBand between nodes"
      precision: BF16
      batch_tokens: "65,536 per GPU"
    outcome: positive
    metric: layer_forward_backward_speedup
    delta: "1.26× at EP 8, 1.41× at EP 16 and 1.48× at EP 32 versus balancing disabled."
    notes: "Same kernels and transport with DeepSeek-V4-Flash routing. Prime reports 47.5 GB/s per GPU as 96% of line rate."
    source_url: "https://www.primeintellect.ai/papers/intellect-4.pdf"
    locator: "Appendix F, Results, expert-parallel scaling paragraph between Tables 9 and 10 (p. 42)"
  - source_label: INTELLECT-4 bounded communication buffers
    scale:
      hardware: "H200, EP 8, identical sizes reported for B300"
      batch_tokens: "4,096 / 8,192 / 16,384 / 32,768 per GPU"
    outcome: positive
    metric: communication_buffer_gib_per_gpu
    delta: "15.9 → 5.4, 25.9 → 8.5, 45.9 → 14.4 and 90.8 → 26.6 GiB, respectively (2.9–3.4× smaller)."
    notes: "At 65,536 tokens per GPU, four chunks used 14.4 GiB. The estimated 170 GiB baseline did not fit, so there is no measured ratio at that size."
    source_url: "https://www.primeintellect.ai/papers/intellect-4.pdf"
    locator: "Appendix F, Table 10 and caption (p. 42)"
sources:
  - title: INTELLECT-4 Technical Report
    url: https://www.primeintellect.ai/papers/intellect-4.pdf
    kind: report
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

1. Each GPU publishes expert counts by NVLink peer writes. Every GPU independently plans from the same table, visiting experts in descending load order. The owner keeps routes up to a target of 1.05× mean GPU load. It relabels overflow in chunks of at least 1,024 routes for the least-loaded helpers. Smaller tails stay home, so the target permits some slack. Layers reuse fixed slots for borrowed experts (Appendix F, Figure 20a).
2. After pulling token rows, dispatch warps stream weights over NVLink while native expert GEMMs run. The writer publishes a ready flag with a release store. The helper finishes native work first and uses an acquire load before reading a borrowed slot via separate TMA descriptors (Figure 20b).
3. Each participant writes its partial weight gradient in FP32. The owner gathers and sums those buffers in FP32 in a deterministic order. Prime explicitly reports bitwise agreement with Mega MoE for outputs and input gradients. Check weight gradients separately against a reference.
4. Across nodes, GPU-initiated InfiniBand transfers carry fixed-size token chunks between matching local rank indices. Results return along the same rails. Weight transfers stay on NVLink within a node.

## Minimal Clean-Room Pseudocode

This illustrates one node after reserving native rows. Supply overflow ranges hottest first and exclude the current owner from helper selection. Unlisted rows stay home. Check actual receive capacity including tails before committing the plan. If placement fails, fall back to a safely buffered or chunked path.

```python
def spill(ranges, capacity, slots, minimum=1024):
    room, free = list(capacity), list(slots)
    plan = []
    for expert, owner, start, end in ranges:
        while end - start >= minimum:
            eligible = [r for r, n in enumerate(room)
                        if r != owner and n >= minimum and free[r] > 0]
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

Start with the reported cap and chunk floor. Budget foreign slots and receive buffers together, enforce device-side bounds and keep a no-spill path. Prime's kernel blog lists H200 with BF16 or blockwise FP8 and B200/B300 with MXFP8 or NVFP4. It lists local EP 8 and InfiniBand configurations at EP 16/32 on H200 or EP 16+ on Blackwell.

### Layer benchmarks

The report's synthetic benchmark uses one DeepSeek-V4-Flash layer with 256 experts, top-6 routing and 16,384 tokens per GPU on one eight-GPU node. Times include forward and backward. The table retains the reported speedups because the displayed milliseconds are rounded (Appendix F, Table 9).

| Routing | Peak / mean | H200 BF16, baseline → balanced (ms) | Speedup | B300 MXFP8, baseline → balanced (ms) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | 1.0× | 39 → 40 | 0.99× | 21 → 22 | 0.99× |
| Zipf, exponent 1.2 | 1.7× | 64 → 47 | 1.36× | 32 → 24 | 1.35× |
| 80% to 16 colocated experts | 6.5× | 246 → 53 | 4.63× | 113 → 30 | 3.81× |
| 95% to 16 colocated experts | 7.6× | 291 → 55 | 5.26× | 131 → 30 | 4.40× |

**Routing replay.** For real SFT loads the mean speedup was 1.20× on H200 BF16 at 32,768 tokens per GPU and 1.22× on B300 MXFP8 at 65,536. Replaying production RL skew gave 1.32×. A separate H200 BF16 sweep held tokens per GPU at 65,536 and measured 1.26×, 1.41× and 1.48× at EP 8, 16 and 32. Prime reports 47.5 GB/s per GPU over InfiniBand and describes this as 96% of line rate (Appendix F, Results).

**Buffer sizing.** With EP 8, bounding the receive allocation reduced memory by a factor of 2.9–3.4 over the measured range. At 4,096 tokens per GPU the allocation fell from 15.9 to 5.4 GiB and at 32,768 from 90.8 to 26.6 GiB. The balanced kernel processed 65,536 tokens in four chunks using 14.4 GiB. The baseline could not fit at that size (Appendix F, Table 10).

## 100-Step Smoke Test

Replay identical routes with balancing on and off for 100 steps, alternating uniform and concentrated traffic. Verify each token-expert pair executes exactly once and no helper crosses nodes. Compare outputs and input gradients bitwise and weight gradients against an FP32 reference. Force slot exhaustion and verify fallback. Record peak rows, copy wait and slowest-rank time.

## Tradeoffs, Failure Modes & Scale Behavior

Small batches may finish native work before borrowed weights arrive. Balanced routes leave little work to redistribute. Stale ready flags risk reading the previous layer's weights. The frontier tag describes the source of routing traces. Neither replay establishes an end-to-end pre-training gain or use on INTELLECT-5-mini.
