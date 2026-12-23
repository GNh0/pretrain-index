---
id: flop-balanced-microbatch-packing
name: FLOP-Balanced Micro-Batch Packing for Variable-Length and Sparse Attention
category: data-mixing-curriculum
secondary_categories: [schedules-batching, parallelism-communication]
modalities: [text]
era: 2026
summary: "Pack whole sequences by length, estimate training FLOPs per pack and use balanced Karmarkar–Karp differencing followed by swaps. Data-parallel ranks keep equal micro-batch counts while reducing the work on the slowest rank."
optimizes: [systems-throughput]
evidence_tier: T3_production_adopted
hardware_backends: [hardware-agnostic]
scale_regimes: [frontier]
scaling_verdict: regime-dependent
blast_radius: data-pipeline
step_overhead: zero
symptoms_addressed: [low-mfu]
edges:
  synergizes_with: [compressed-hybrid-attention-csa-hca, hybrid-sparse-context-parallelism]
  evolved_from: [document-packing-intra-doc-masking]
observations:
  - source_label: INTELLECT-4 RL rollout assignment
    scale:
      hardware: "192 B200 GPUs, 24 data-parallel ranks"
      seq_len: "256k tokens per micro-batch"
    outcome: neutral
    metric: data_parallel_assignment
    delta: "Prime assigned equal numbers of packs per rank by estimated training FLOPs, with planning overlapped with the preceding step."
    notes: "The report describes the deployed algorithm without an isolated speedup against token balancing."
    source_url: "https://www.primeintellect.ai/papers/intellect-4.pdf"
    locator: "Section 2.1.3, Micro-batch balancing (p. 8) and Appendix E, steps 1–3 (p. 40)"
sources:
  - title: INTELLECT-4 Technical Report
    url: https://www.primeintellect.ai/papers/intellect-4.pdf
    kind: report
---

## Mechanism

Two packs can have the same token count and very different critical paths. A dense causal document of length $n$ contributes $n(n+1)/2$ query-key pairs. Splitting that length across independent documents removes all cross-document pairs. In sparse attention, the local window saturates, but the CSA indexer and HCA still scan growing compressed prefixes.

1. Sort whole rollouts longest first and insert each into the earliest pack that fits. Preserve document masks and positions.
2. Sum training work over each pack's individual sequence lengths. Include token-linear work, window attention, selected CSA entries, HCA entries and indexer scoring.
3. Form groups of $P_{\mathrm{DP}}$ packs with one pack per rank. Repeatedly merge the two groups with the largest internal load spreads by matching heavy bundles to light ones. This balanced Karmarkar–Karp variant preserves equal bundle sizes. Swap individual packs across ranks while the maximum load strictly decreases.

All ranks can reconstruct the plan from the same ordered length metadata without a central scheduler. Prime computes it while the previous step runs.

## Minimal Clean-Room Pseudocode

Appendix E specifies the cost components but omits the coefficients. This illustrative estimator counts complete blocks strictly before each query. Supply integer FLOPs per token or pair, including applicable layer counts, head widths, backward work and recomputation. Match boundary conventions to the kernel. `dense` can include full-attention layers.

```python
from itertools import combinations

def pack(lengths, limit):
    bins, room = [], []
    for i in sorted(range(len(lengths)), key=lambda i: (-lengths[i], i)):
        n = lengths[i]
        if not 0 < n <= limit:
            raise ValueError("sequence outside pack capacity")
        j = next((j for j, free in enumerate(room) if free >= n), len(bins))
        if j == len(bins):
            bins.append([])
            room.append(limit)
        bins[j].append(i)
        room[j] -= n
    return bins

def pairs(n, stride, cap=None):
    # Sum min(floor(t / stride), cap) for t in range(n).
    end = n if cap is None else min(n, cap * stride)
    blocks, tail = divmod(end, stride)
    return stride * blocks * (blocks - 1) // 2 + blocks * (tail + n - end)

def flops(n, token, window, csa, hca, index, dense=0):
    return (token * n + dense * n * (n + 1) // 2
            + window * (n + pairs(n, 1, 127))
            + csa * pairs(n, 4, 512) + hca * pairs(n, 128)
            + index * pairs(n, 4))

def assign(cost, ranks):
    if ranks < 1 or not cost or len(cost) % ranks:
        raise ValueError("need complete groups of packs")
    order = sorted(range(len(cost)), key=lambda i: (-cost[i], i))
    groups = [[(cost[i], [i]) for i in order[j:j + ranks]]
              for j in range(0, len(order), ranks)]
    while len(groups) > 1:
        groups.sort(key=lambda g: g[0][0] - g[-1][0])
        a, b = groups.pop(), groups.pop()
        merged = [(x + y, u + v) for (x, u), (y, v) in zip(a, reversed(b))]
        groups.append(sorted(merged, reverse=True))

    loads, plan = map(list, zip(*groups[0]))
    while True:
        peak = max(loads)
        best, move = peak, None
        for a, b in combinations(range(ranks), 2):
            if max(loads[a], loads[b]) < peak:
                continue
            rest = max((v for r, v in enumerate(loads) if r not in (a, b)), default=0)
            for i, x in enumerate(plan[a]):
                for j, y in enumerate(plan[b]):
                    d = cost[x] - cost[y]
                    trial = max(rest, loads[a] - d, loads[b] + d)
                    if trial < best:
                        best, move = trial, (a, b, i, j, d)
        if move is None:
            return plan
        a, b, i, j, d = move
        plan[a][i], plan[b][j] = plan[b][j], plan[a][i]
        loads[a] -= d
        loads[b] += d

def schedule(lengths, limit, ranks, weights):
    bins = pack(lengths, limit)
    cost = [sum(flops(lengths[i], **weights) for i in batch) for batch in bins]
    return [[bins[j] for j in row] for row in assign(cost, ranks)]
```

## Hyperparameter Knobs & Safe Defaults

Use stable global sequence IDs and identical integer coefficients on all ranks. The example defaults for pair counts follow Appendix D, Figure 15. If the pack count is indivisible, repack into complete groups before assignment, for example by splitting multi-document packs at document boundaries when possible. Reject oversized rollouts explicitly. Keep global loss normalization independent of assignment.

## 100-Step Smoke Test

Alternate long single documents with packs of many short sequences. Compare plan hashes across ranks, check exact sequence coverage, pack capacity and equal collective counts. Replay the same batches with token-only placement. Log peak and mean predicted FLOPs, slowest-rank backward time, collective wait and planning time exposed between steps. Check that the global gradient matches within reduction tolerance.

## Tradeoffs, Failure Modes & Scale Behavior

Zero overhead assumes background planning finishes in time and adds no training kernels. The exhaustive swap search can become expensive. It reaches a local optimum and cannot divide an individual costly rollout. Uniform short sequences offer little opportunity. Padding, routing skew and memory bandwidth can make FLOPs a poor latency predictor.
