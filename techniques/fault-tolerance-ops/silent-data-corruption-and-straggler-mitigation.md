---
id: silent-data-corruption-and-straggler-mitigation
name: Silent Data Corruption (SDC) Detection & Straggler Quarantine
hardware_backends: [cuda-multi-node]
category: fault-tolerance-ops
modalities:
  - modality-agnostic
era: 2024
summary: "Combines pre-flight bare-metal GPU canary checks, lightweight runtime GEMM/checksum validation, and automated straggler detection to isolate silently corrupt or thermally throttled GPUs before they poison multi-trillion-token runs."
optimizes:
  - stability
  - systems-throughput
evidence_tier: T3_production_adopted
aliases:
  - SDC Detection
  - Straggler Detection
  - GPU Canary Health Checks
scale_regimes:
  - large
  - frontier
scaling_verdict: large-scale-only
trades_off: []
blast_radius: distributed-kernel
symptoms_addressed:
  - loss-spike
  - grad-norm-explosion
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - autonomous-operator-and-research-agents
    - async-checkpointing-and-elastic-recovery
    - batch-skipping-and-checkpoint-rollback
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "The Llama 3 Herd of Models (Meta Infrastructure Post-Mortem)"
    date: "2024-07"
    scale:
      params_total: "405B (16,384 H100 GPUs over 54 days)"
      tokens: "15.6T"
      precision: "bf16"
    outcome: positive
    metric: "effective_training_time"
    delta: "Achieved >90% effective training time despite 419 unexpected interruptions (58.7% GPU/HBM faults) via automated diagnostics, silent-corruption detection, and fast quarantine"
    notes: "Revealed that 3 silent data corruption events occurred across 16K GPUs—undetected by ECC—requiring deterministic replay and checksum diagnostics to isolate."
    source_url: "https://arxiv.org/abs/2407.21783"
    locator: "Section 3.3.2, Table 4"
  - source_label: "MegaScale (ByteDance, NSDI 2024)"
    date: "2024-02"
    scale:
      params_total: "175B (12,288 GPUs)"
      precision: "bf16"
    outcome: positive
    metric: "straggler_and_fault_recovery"
    delta: "Cut straggler diagnosis from hours to minutes via intra-step CUDA event tracing, network RDMA telemetry, and pre-flight NCCL/GEMM stress tests"
    notes: "Showed a single degraded NIC or throttled GPU drops collective throughput across all 12,288 GPUs."
    source_url: "https://arxiv.org/abs/2402.15627"
    locator: "Section 4, Section 5.3"
sources:
  - title: "The Llama 3 Herd of Models"
    url: "https://arxiv.org/abs/2407.21783"
    kind: report
  - title: "MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs"
    url: "https://arxiv.org/abs/2402.15627"
    kind: paper
---

## Mechanism

ECC catches single-bit HBM flips, **not** silent computational faults inside Tensor Core ALU pipelines, SRAM control logic, or corrupted interconnects (**Silent Data Corruption — SDC**). On a 1,000–16,000 GPU cluster, a single silently defective GPU emits garbage activations or gradients that immediately All-Reduce across the entire cluster, masquerading as an inexplicable "optimizer instability" or sudden NaN spike! Similarly, a single thermally throttled GPU or flaky InfiniBand port acts as a **straggler** that stalls every synchronized collective on the cluster.

Production frontier clusters defend against both via a 3-layer shield:
1. **Pre-flight & Periodic Canary Tests:** Before admitting any node into a training job (and during maintenance windows), run deterministic BF16/FP8 GEMM golden-checksum comparisons, HBM bandwidth sweeps, and pairwise NCCL All-Reduce benchmarks to quarantine slow or bit-flipping GPUs.
2. **Runtime Gradient / Norm Anomaly Isolation:** Log **per-rank local gradient norms and NaN counts *before* All-Reduce**! If rank 417 suddenly spikes to `1e6` while all other 1,023 ranks sit at `0.8`, it is a hardware SDC or bad micro-batch on rank 417—NOT a model architecture bug!
3. **Zero-Overhead Straggler Telemetry:** Track per-rank barrier arrival timestamps (or NCCL flight-recorder timings) on lightweight heartbeat intervals to pinpoint which physical GPU/NIC is consistently last to enter collectives.

## Minimal Clean-Room Pseudocode

```python
import torch

@torch.no_grad()
def pre_allreduce_rank_health_check(model, max_ok_norm: float = 1e4) -> tuple[bool, float]:
    # Run BEFORE DP All-Reduce so a single SDC-corrupted GPU is caught locally!
    sq_sum = sum(p.grad.detach().float().pow(2).sum() for p in model.parameters() if p.grad is not None)
    local_norm = sq_sum.sqrt().item()
    is_healthy = torch.isfinite(torch.tensor(local_norm)).item() and (local_norm < max_ok_norm)
    return is_healthy, local_norm
```

## Hyperparameter Knobs & Safe Defaults

- Never skip logging **pre-All-Reduce** per-rank NaN / local grad norm; once All-Reduce runs, a single GPU's `NaN` contaminates every rank and destroys all evidence of which node caused it.
- Keep a small pool of hot-standby nodes (`1–2%` of cluster) so quarantined nodes swap cleanly without shrinking global batch size.

## 100-Step Smoke Test

- Run a 30-second deterministic GEMM golden-hash check across all GPUs (`torch.matmul(A_fixed, B_fixed).sum()` compared via `all_gather` across ranks): every identical GPU SKU must produce the **exact same bit pattern**; any outlier GPU must be cordoned immediately before starting training.

## Tradeoffs, Failure Modes & Scale Behavior

- Negligible on single-node (`8 GPU`) runs except when renting flaky cloud bare-metal instances (where pre-flight thermal/HBM/GEMM certification still pays off massively!).
- Existential above `256+` GPUs: without pre-All-Reduce anomaly logging and canary checks, teams routinely waste weeks blaming optimizers or data mixes for what was actually one defective GPU.
