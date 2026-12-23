---
id: checkpointless-elastic-fault-tolerance
name: "Checkpoint-Less Resilient Training via Redundant Pipelines & Fault-Tolerant Process Groups (Bamboo, Oobleck & TorchFT)"
hardware_backends: [cuda-multi-node]
category: fault-tolerance-ops
modalities:
  - modality-agnostic
era: 2023
summary: "Absorbs node failures and spot-instance preemptions in-flight without crashing the job or rolling back to checkpoints: Bamboo tucks redundant layer computation into pipeline bubbles, Oobleck uses pre-planned pipeline templates with f+1 replicas, and PyTorch TorchFT rebuilds healthy HSDP/LocalSGD replica groups per step via a Lighthouse coordinator."
optimizes:
  - stability
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - Bamboo
  - Oobleck
  - TorchFT
  - Checkpoint-Less Training
  - Redundant Pipeline Training
  - Fault-Tolerant HSDP
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: regime-dependent
trades_off:
  - compute-efficiency
  - systems-throughput
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - zero-fsdp-sharding
    - diloco-and-low-comm-training
    - decentralized-elastic-mesh-opendiloco
    - async-checkpointing-and-elastic-recovery
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Bamboo (Thorpe et al., NSDI 2023)"
    date: "2023-04"
    scale:
      params_total: "GPT/BERT/vision models on AWS preemptible spot GPUs"
      precision: "fp16/fp32"
    outcome: positive
    metric: "spot_preemption_goodput_and_cost"
    delta: "Embedded redundant pipeline layer computations inside existing idle PP bubbles to survive frequent cloud spot preemptions without global checkpoint rollbacks, sharply lowering training cost per epoch"
    notes: "Tradeoff: retains one extra redundant layer copy in HBM per pipeline stage and pays minor extra FLOPs when failures are rare."
    source_url: "https://www.usenix.org/conference/nsdi23/presentation/thorpe"
    locator: "Section 3-5, Evaluation"
  - source_label: "Oobleck (Jang et al., University of Michigan, SOSP 2023)"
    date: "2023-10"
    scale:
      params_total: "Multi-node LLM training (GPT/BERT up to 64 GPUs)"
      precision: "fp16/bf16"
    outcome: positive
    metric: "failover_time_and_throughput"
    delta: "Guaranteed instant failover across up to f simultaneous node failures using pre-computed heterogeneous pipeline templates with f+1 replica sets, avoiding costly job restarts and checkpoint reloads"
    notes: "Eliminates idle redundant computation overhead of Bamboo by exploiting live data-parallel replicas."
    source_url: "https://github.com/SymbioticLab/Oobleck"
    locator: "README & SOSP '23 paper summary"
  - source_label: "PyTorch TorchFT (Meta PyTorch, 2024–2025)"
    date: "2024-11"
    scale:
      params_total: "HSDP / DDP / LocalSGD replica groups (TorchTitan integration)"
      precision: "bf16/fp8"
    outcome: positive
    metric: "per_step_fault_tolerance"
    delta: "Coordinated independent replica groups via a lightweight Lighthouse server, detecting dead peers within seconds and executing All-Reduce only over healthy replicas with zero job crash"
    notes: "Enables fault-tolerant HSDP (replica-level recovery) and hot-spare rejoin directly inside native PyTorch loops."
    source_url: "https://github.com/meta-pytorch/torchft"
    locator: "README & torchft/manager.py"
assumptions:
  relies_on:
    - "Replica redundancy (at least 2 independent DP/HSDP/pipeline replicas) or redundant stage memory"
    - "Fast per-step peer abort/timeout mechanisms so a hanging peer cannot block surviving NCCL collectives indefinitely"
    - "Coordinator service (e.g., TorchFT Lighthouse) running on a reliable fault domain outside training nodes"
  why_it_stalled: "Classic NCCL process groups abort globally on a single peer failure and can hang during teardown; redundant layers/replicas spend extra FLOPs/VRAM, and dropping a failed replica shrinks the effective global batch size for that step unless accounted for via token-sum scaling or resampled micro-batches."
sources:
  - title: "Bamboo: Making Preemptible Instances Resilient for Affordable Training of Large DNNs (NSDI '23)"
    url: "https://www.usenix.org/conference/nsdi23/presentation/thorpe"
    kind: paper
  - title: "Oobleck: Resilient Distributed Training Using Pipeline Templates (SOSP '23)"
    url: "https://github.com/SymbioticLab/Oobleck"
    kind: repository
  - title: "PyTorch TorchFT: Fault-Tolerant Training Library"
    url: "https://github.com/meta-pytorch/torchft"
    kind: repository
---

## Problem & Motivation

Standard large-scale training obeys **fail-stop global restart** semantics: when 1 out of 4,096 GPUs dies (or gets preempted on cloud spot instances), NCCL tears down *all 4,095 healthy GPUs*, throws away steps since the last checkpoint, waits for scheduler replacement, and reloads terabytes of weights. At low MTBF (`1–2 hours`), restarts burn **10%–30% of total GPU-hours**!

**Checkpoint-less elastic training** keeps surviving replicas running **continuously in-flight**—reconfiguring around dead nodes in seconds and letting fresh replacements catch up directly from healthy peers over RDMA.

## Mechanism & Clean-Room Architecture

Three complementary fault-tolerant patterns:

1. **Redundant Pipeline Bubbles (Bamboo):** Each stage `r` keeps a replica of stage `(r + 1)`'s weights in HBM and runs redundant forward passes of `(r + 1)` inside idle pipeline bubble slots. If node `(r + 1)` vanishes mid-step, node `r` immediately supplies its already-computed redundant activations/grads while the pipeline continues seamlessly!
2. **Pre-Planned Pipeline Templates (Oobleck):** Pre-computes a set of heterogeneous pipeline configurations (mixing fast/slow stage splits) and guarantees **`f + 1` replica states** exist across DP pipelines. When `k <= f` nodes crash, surviving GPUs switch instantaneously to a pre-validated template—reconstructing optimal load balance *without* paying Bamboo's per-step redundant compute cost.
3. **Fault-Tolerant HSDP & Per-Step Quorum (PyTorch TorchFT):**
   - Partition `N` GPUs into `R` independent **replica groups** (e.g., each replica group is an 8-GPU or 64-GPU `FSDP2` island).
   - A tiny stateless **Lighthouse** server runs health checks and tracks the live quorum before every step.
   - Inside `torchft.Manager`, wrap the `All-Reduce` / optimizer step: if replica `j` fails *mid-step*, TorchFT **aborts only the cross-replica group**, excludes replica `j`, synchronizes gradients among the `R - 1` healthy replicas, and steps forward! When replica `j` restarts, it **hot-hydrates live weights + optimizer state** directly from a healthy peer (`state_dict` over RDMA/TCP)—never pausing healthy GPUs!

```python
# Conceptual PyTorch TorchFT per-step fault-tolerant replica training loop
# (See meta-pytorch/torchft Manager & ProcessGroupBabyNCCL / Gloo)
def ft_train_step(manager, model, optimizer, batch):
    # 1. Establish quorum of healthy replica groups BEFORE collectives
    manager.start_quorum()
    optimizer.zero_grad()

    loss = model(batch)
    loss.backward()

    # 2. Fault-tolerant gradient All-Reduce across live replicas ONLY;
    #    aborts cleanly if a peer dies instead of hanging the whole cluster!
    manager.allreduce_gradients(model.parameters())

    if manager.should_commit():
        # Commit optimizer step identically across all surviving replicas
        optimizer.step()
    # If replica lost quorum mid-step, skip commit & re-sync weights from a healthy peer on next quorum
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Effective Batch Size & LR Drift on Dropout:** Dropping 1 out of 4 replicas reduces global batch size by 25% on that step! If you use simple mean gradient averaging without scaling or skipping/compensating, effective LR/noise scale shifts abruptly—and token counts per step lose strict determinism (`stateful-dataloader-resumption-bugs`). Always track exact global `tokens_seen` and ensure `min_replica_quorum` prevents tiny noisy steps (e.g., `1/8` replicas).
- **NCCL Teardown Hangs:** Standard NCCL collectives hang for `TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC` (default 10–30 min!) before throwing an exception when a peer silently drops off the network. TorchFT relies on **short abortable watchdogs (`ProcessGroupBabyNCCL` / Gloo control planes)** and tight timeouts (`5–30s`).
- **Silent State Divergence Between Replicas:** If a replica applies an optimizer step while another replica hits a transient error and skips it ("split-brain"), the two replicas train different models silently! Always enforce a strict **two-phase commit (`should_commit()`)** over the Lighthouse control plane *before* calling `optimizer.step()`.
- **HBM Cost of Redundancy:** Bamboo stores `2×` stage parameters per GPU; on frontier models running near HBM limits, replica-based recovery (`Oobleck` / `TorchFT HSDP`) avoids doubling local stage parameter footprint.
- **Persistent Checkpoints Still Required:** If a cluster-wide power trip or software bug kills *all* replicas simultaneously, checkpoint-less training loses everything unless paired with periodic `async-checkpointing-and-elastic-recovery`.

## Knobs & Hyperparameters

| Knob | Typical Range | Effect & Tuning Rule |
|---|---|---|
| `min_quorum_size` | `>= 0.5 * num_replicas` | Blocks commits if too many replicas vanish simultaneously (prevents noisy steps / split-brain). |
| `replica_group_size` | `8 – 64` GPUs (`FSDP` shard) | Failure blast radius is 1 replica group; smaller groups = cheaper failures, more inter-replica sync. |
| `heartbeat_timeout` | `10s – 30s` | Tight enough for fast failover; loose enough to avoid false evictions on GC/NCCL hiccups. |
| `use_local_sgd` (TorchFT) | `H = 1` (sync) or `H > 1` (async) | Pairing with LocalSGD/DiLoCo dramatically slashes cross-replica sync frequency. |
| `durable_backup_interval` | `1000 – 5000` steps | Safety net against simultaneous total-cluster crashes or software bugs. |

## 100-Step Smoke Test

1. Start 3 replica groups with TorchFT + Lighthouse (`min_quorum_size=2`).
2. `kill -9` Replica 2 at step 30. Verify Replicas 0 and 1 detect death, rebuild quorum, commit step 31+ with **zero crash**, and drop zero NaNs.
3. Relaunch Replica 2 at step 45; verify it fetches live `model + optimizer` state from Replica 0 and rejoins step 46+ with identical parameter checksums (`torch.equal` or `< 1e-6` diff across replicas!).

## When NOT to Use

- Do **not** use checkpoint-less recovery for single-replica runs (`PP` across all GPUs with no DP redundancy)—there is no surviving peer to carry the model state.
- Avoid Bamboo's redundant layer FLOPs on reliable dedicated H100/B200 clusters where failures occur hours apart and fast P2P DRAM recovery (`in-memory-p2p-and-unified-checkpointing`) wastes zero steady-state compute.
