---
id: slice-granularity-elastic-training
name: "Slice-Granularity In-Flight Elastic Training (Pathways / Gemini 2.5)"
hardware_backends: [cuda-multi-node, tpu]
category: fault-tolerance-ops
modalities:
  - modality-agnostic
era: 2025
summary: "Keeps frontier multi-pod training running continuously when hardware faults strike multiple times per hour: instead of halting the entire cluster for 10+ minutes to reschedule healthy machines, Pathways drops only the faulted accelerator slice in-flight and resumes on surviving slices within tens of seconds, sustaining ~97% throughput while the failed slice recovers."
optimizes:
  - stability
  - systems-throughput
evidence_tier: T3_production_adopted
aliases:
  - Slice-Granularity Elasticity
  - Pathways Elastic Training
  - In-Flight Slice Dropping
scale_regimes:
  - large
  - frontier
scaling_verdict: large-scale-only
trades_off:
  - compute-efficiency
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - synchronous-multicluster-ai-wan-training
    - silent-data-corruption-and-straggler-mitigation
    - checkpointless-elastic-fault-tolerance
    - token-sum-gradient-accumulation-fix
  conflicts_with: []
  evolved_from:
    - checkpointless-elastic-fault-tolerance
    - async-checkpointing-and-elastic-recovery
observations:
  - source_label: "Gemini 2.5 Technical Report (Google DeepMind, arXiv:2507.06261)"
    date: "2025-07"
    scale:
      params_total: "Multiple 8,960-chip TPU v5p pods across multiple datacenters"
      precision: "bf16"
    outcome: positive
    metric: "interruption_overhead_and_goodput"
    delta: "Cut fault interruption overhead from 10+ minutes to tens of seconds, sustaining ~97% throughput while faulted slices recovered; overall productive TPU compute goodput reached 93.4%"
    notes: "Hardware faults occurred multiple times per hour at this scale; roughly half of all non-compute wall-clock time went to elastic reconfigurations and half to rare tail cases where elasticity failed."
    source_url: "https://arxiv.org/abs/2507.06261"
    locator: "Systems / Reliability & Goodput Section"
  - source_label: "Gemini 2.5 Split-Phase SDC Replay (companion controller reliability telemetry)"
    date: "2025-07"
    scale:
      params_total: "Multiple 8,960-chip TPU v5p pods"
      precision: "bf16"
    outcome: positive
    metric: "sdc_isolation_and_replay_overhead"
    delta: "~0.25% of training steps replayed for suspected SDC (~6% uncovered genuine hardware corruption) and ~4.5% of steps spent on debugging replays/rollbacks"
    notes: "Pairs slice-granularity elasticity with remote-Python deterministic replay checks across TPU workers."
    source_url: "https://arxiv.org/abs/2507.06261"
    locator: "Systems / SDC & Reliability Section"
assumptions:
  relies_on:
    - "Multi-slice replica topology (multiple independent model-replica pods/slices bridged by a decoupled single controller such as Pathways)"
    - "Fast per-slice failure detection and reconfigurable collective groups that exclude the dead slice without tearing down surviving slices"
    - "Global batch accounting / token-sum gradient normalization so temporarily running with (S - 1) / S slices keeps effective step scaling well-behaved"
  why_it_stalled: "Standard SPMD jobs bind every accelerator into a single immutable world communicator: one failing chip inside a 32,000+ chip run kills the entire job, triggering 10+ minutes of scheduler drain, replacement provisioning, XLA/CUDA graph recompilation, and checkpoint restoration."
sources:
  - title: "Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities"
    url: "https://arxiv.org/abs/2507.06261"
    kind: paper
  - title: "Pathways: Asynchronous Distributed Dataflow for ML (MLSys 2022)"
    url: "https://arxiv.org/abs/2203.12533"
    kind: paper
---

## Mechanism

At multi-pod frontier scale (e.g., multiple 8,960-chip TPU v5p pods), chip, HBM, optical transceiver, or host failures strike **multiple times per hour**. Traditional fail-stop job restart loses 10+ minutes per fault to teardown, rescheduling, and checkpoint reload — cutting effective training goodput dramatically even when individual chips are healthy 99.99% of the time.

**Slice-granularity elastic training** raises the unit of failure isolation from "1 chip crashes the entire job" to **"1 slice drops out of the active replica ring while all surviving slices keep stepping"**:

1. **Decoupled Single-Controller Mesh (Pathways):** A centralized control plane manages `S` homogeneous model-replica slices (each slice is a complete model copy executing TP/FSDP/PP internally over fast local ICI/NVLink).
2. **In-Flight Slice Eviction (Tens of Seconds):** When a health check or collective timeout flags a chip inside slice `k`, the controller aborts only the active cross-slice reduction, updates the live replica mask to exclude slice `k`, and immediately re-executes / continues training on the remaining `S - 1` healthy slices — **without** draining healthy slices, recompiling per-slice executables, or rolling back to durable disk storage.
3. **Background Slice Repair & Hot Rejoin:** Cluster orchestration repairs or swaps the failed machine inside slice `k` asynchronously. Once slice `k` passes burn-in diagnostics, it pulls the latest live model + optimizer state directly from a healthy peer slice (in-memory peer copy) and re-enters the active replica mask cleanly at the next step boundary.
4. **Tail Goodput Accounting:** Overall productive compute goodput reflects both elastic drops (~97% throughput sustained during slice recovery) and rare tail faults (e.g., controller bugs or simultaneous multi-slice events) where full-job fallback recovery is still required.

## Minimal Clean-Room Pseudocode

```python
from typing import Dict, List

class SliceElasticCoordinator:
    """Conceptual Pathways-style controller managing S model-replica slices in-flight."""
    def __init__(self, slice_ids: List[str], min_quorum_frac: float = 0.75):
        self.all_slices = list(slice_ids)
        self.healthy: List[str] = list(slice_ids)
        self.min_quorum = max(1, int(len(slice_ids) * min_quorum_frac))

    def step(self, batch_by_slice: Dict[str, object], step_fn, reduce_fn, apply_fn):
        # 1. Dispatch local forward/backward across currently healthy slices
        grads_by_slice = {}
        failed_now = []
        for sid in list(self.healthy):
            try:
                grads_by_slice[sid] = step_fn(sid, batch_by_slice[sid])
            except Exception:
                failed_now.append(sid)

        # 2. Drop faulted slices in-flight (tens of seconds vs 10+ min cluster restart)
        for sid in failed_now:
            self.healthy.remove(sid)
            self._schedule_background_repair(sid)

        if len(self.healthy) < self.min_quorum:
            raise RuntimeError("Below minimum replica quorum; fall back to checkpoint recovery")

        # 3. Reduce ONLY over surviving slices and normalize by exact token count
        global_grad = reduce_fn([grads_by_slice[sid] for sid in self.healthy])
        apply_fn(self.healthy, global_grad)

    def try_rejoin(self, sid: str, source_healthy_sid: str, sync_state_fn):
        """Hot-hydrate recovered slice directly from a healthy peer memory copy."""
        if sid not in self.healthy:
            sync_state_fn(src=source_healthy_sid, dst=sid)
            self.healthy.append(sid)

    def _schedule_background_repair(self, sid: str):
        pass  # Async drain, diagnostics, replacement, and burn-in outside critical path
```

## Hyperparameter Knobs & Safe Defaults

- **Slice size granularity:** Make each slice the **smallest topology unit that holds 1 complete model replica** (typically 1 pod/sub-pod or NVL72 domain). Smaller slices = smaller fraction of throughput lost per fault (`1/S`).
- **Minimum replica quorum:** Enforce `min_quorum >= 0.75 * S` (or `0.5 * S` on smaller fleets) so rare simultaneous faults pause and recover cleanly rather than committing tiny high-variance optimizer steps.
- **Batch normalization under dropout:** Either resample the dropped slice's micro-batches across surviving slices (keeping exact global batch size) or use **token-sum normalization** (`token-sum-gradient-accumulation-fix`) and track exact `tokens_seen` per step.
- **Pairing with SDC detection:** Always pair with lightweight remote checks / deterministic replay (`silent-data-corruption-and-straggler-mitigation`) so a silently corrupted slice is evicted before polluting healthy weights.

## 100-Step Smoke Test

- Launch 4 replica slices (or simulated sub-groups) with `min_quorum = 2`.
- Inject a synthetic slice failure at step 25: verify the job drops slice 3 in seconds, continues stepping smoothly on slices `0–2` with zero NaNs and exact global-token logging, and hits no full-cluster teardown.
- Re-admit slice 3 at step 45 via peer state sync: verify exact checksum equality (`max_diff == 0` in BF16 or `< 1e-6` in FP32) between slice 3 and slice 0 before step 46 commits.

## Tradeoffs, Failure Modes & Scale Behavior

- **Blast radius vs replication factor:** When running only 1–2 slices (small clusters), dropping 1 slice loses 50%–100% of compute; slice-granularity elasticity shines specifically at **frontier multi-pod scale (`S >= 8–32+` slices)**.
- **Non-elastic tail events:** Even in Gemini 2.5's production stack, roughly **half** of remaining non-compute wall-clock time came from rare tail cases where elasticity itself failed (requiring fallback to `async-checkpointing-and-elastic-recovery` / redundant in-memory checkpoints).
- **RNG / dataloader determinism:** Careless batch skipping when dropping a slice breaks sample-order reproducibility (`stateful-dataloader-resumption-bugs`); persist per-slice shard cursors explicitly in the coordinator.
