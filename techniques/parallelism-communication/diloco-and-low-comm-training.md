---
id: diloco-and-low-comm-training
name: DiLoCo, Streaming DiLoCo & DeMo (Low-Communication Decentralized Pre-training)
hardware_backends: [cuda-multi-node]
category: parallelism-communication
modalities:
  - text
  - multimodal
era: 2023
summary: "Replaces every-step All-Reduce with H=50-500 local inner AdamW steps per compute island followed by outer Nesterov pseudo-gradient synchronization (DiLoCo) or DCT-compressed decoupled momentum (DeMo), slashing cross-datacenter bandwidth by 100x-500x."
optimizes:
  - systems-throughput
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - DiLoCo
  - Streaming DiLoCo
  - Decoupled DiLoCo
  - DeMo
  - Local SGD Outer Nesterov
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: optimizer-loop
symptoms_addressed:
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - adamw-decoupled
    - wsd-schedule
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "DiLoCo: Distributed Low-Communication Training (Douillard et al., Google DeepMind)"
    date: "2023-11"
    scale:
      params_total: "150M-400M (8 islands)"
      precision: "bf16"
    outcome: positive
    metric: "communication_reduction_and_perplexity"
    delta: "Matched fully synchronous AdamW perplexity while communicating 500x less often (H=500 local steps) using outer Nesterov momentum (lr=0.7, beta=0.9)"
    notes: "Showed outer Nesterov momentum is essential—plain FedAvg (outer SGD without momentum) degrades badly."
    source_url: "https://arxiv.org/abs/2311.08105"
    locator: "Section 3-4, Table 1-2"
  - source_label: "Streaming DiLoCo (Douillard et al., Google DeepMind)"
    date: "2025-01"
    scale:
      params_total: "1B -> 10B+ across geo-distributed islands"
      precision: "bf16 + 4-bit outer sync"
    outcome: positive
    metric: "bandwidth_and_scaling_efficiency"
    delta: "Cut peak bandwidth by >100x via staggered layer-fragment streaming + 4-bit outer pseudo-gradient quantization, matching synchronous training at 10B scale while tolerating much larger effective batch sizes"
    notes: "Surprisingly acted as a mild regularizer that allowed scaling beyond standard synchronous critical batch size."
    source_url: "https://doi.org/10.52202/087201-0390"
    locator: "Section 3-5"
  - source_label: "DeMo: Decoupled Momentum Optimization (Peng et al., Nous Research, ICLR 2026)"
    date: "2024-11"
    scale:
      params_total: "300M-1B+"
      precision: "bf16"
    outcome: positive
    metric: "comm_compression_vs_adamw"
    delta: "Matched or beat synchronous AdamW while compressing inter-node gradient communication by >100x via top-k Discrete Cosine Transform (DCT) extraction of fast-moving momentum components"
    notes: "Synchronizes every step over tiny compressed DCT packets instead of blocking for H=500 steps."
    source_url: "https://arxiv.org/abs/2411.19870"
    locator: "Section 3-4, Figure 1-3"
sources:
  - title: "DiLoCo: Distributed Low-Communication Training of Language Models"
    url: "https://arxiv.org/abs/2311.08105"
    kind: paper
  - title: "Streaming DiLoCo with overlapping communication"
    url: "https://doi.org/10.52202/087201-0390"
    kind: paper
  - title: "DeMo: Decoupled Momentum Optimization"
    url: "https://arxiv.org/abs/2411.19870"
    kind: paper
---

## Mechanism

Training across multiple datacenters (or cheap Ethernet-linked clusters without unified InfiniBand) fails under synchronous DDP/FSDP because All-Reduce stalls every step on WAN latency.
- **DiLoCo (Two-Level Optimization):** `M` independent islands each run `H` local steps (`H = 50–500`) of an inner optimizer (`adamw-decoupled`), producing local weights `θ_m^(t)`. Every `H` steps, islands average their **pseudo-gradients** `Δ = (1/M) sum_m (θ^(t-1) - θ_m^(t))` and apply one step of an **outer Nesterov SGD** optimizer (`lr_outer ≈ 0.7`, `beta_outer ≈ 0.9`).
- **Streaming DiLoCo:** Instead of syncing the entire model at step `H` (causing a huge network burst), partitions layers into fragments synced sequentially on staggered schedules overlapped with compute, plus `FP4` outer pseudo-gradient quantization.
- **DeMo:** Keeps momentum local on every rank, extracts only the top-`k` largest-energy **Discrete Cosine Transform (DCT)** frequencies of each rank's momentum tensor every step, synchronizes those tiny compressed packets, and subtracts the synced component back from local momentum (error feedback).

## Minimal Clean-Room Pseudocode

```python
import torch

@torch.no_grad()
def diloco_outer_step(global_params, local_params, outer_buf, all_reduce_mean, outer_lr=0.7, outer_mu=0.9):
    # Called once every H inner steps (after syncing local replicas)
    for g_p, l_p, buf in zip(global_params, local_params, outer_buf):
        pseudo_grad = g_p.float() - l_p.float()
        all_reduce_mean(pseudo_grad)
        # Outer Nesterov momentum update (critical vs plain FedAvg)
        buf.mul_(outer_mu).add_(pseudo_grad)
        nesterov_grad = pseudo_grad + outer_mu * buf
        g_p.copy_((g_p.float() - outer_lr * nesterov_grad).to(g_p.dtype))
        l_p.copy_(g_p)
```

## Hyperparameter Knobs & Safe Defaults

- **Inner steps `H`:** `H = 50–100` for high-precision parity at `>= 1B`; `H = 200–500` when WAN bandwidth is severely constrained.
- **Outer optimizer:** Outer **Nesterov momentum** (`outer_lr = 0.7`, `outer_mu = 0.9`) is non-negotiable; plain averaging (`outer_lr = 1.0, mu = 0`) lags badly.
- **Warmup sync:** Start with synchronous training (or tiny `H = 10`) during the initial LR warmup before raising `H` to `100–500` so islands don't drift into separate basins early.

## 100-Step Smoke Test

- Log mean L2 distance between island replicas `||θ_i - θ_mean|| / ||θ_mean||` right before each outer sync: distance should remain small (`< 0.05–0.10`) and loss right *after* an outer Nesterov sync should drop smoothly (if loss jumps sharply upward on every sync, `H` or `outer_lr` is too high).

## Tradeoffs, Failure Modes & Scale Behavior

- DiLoCo requires storing one extra copy of global parameters + outer momentum buffer (`+8 bytes/param` on CPU/HBM) per island.
- At `>10B` scale, **Streaming DiLoCo** is strongly preferred over vanilla DiLoCo to eliminate the massive sync spike at step `H`.
