---
id: preflight-burn-in-and-automated-remediation
name: "Cluster Commissioning Burn-In, Pre-Flight DCGM/NCCL Gates & Automated Node Quarantine (NVSentinel)"
hardware_backends: [cuda-multi-node]
category: fault-tolerance-ops
modalities:
  - modality-agnostic
era: 2024
summary: "Prevents avoidable mid-run crashes on thousand-GPU clusters via multi-day burn-in campaigns, gang-aware admission-webhook pre-flight init containers running dcgm diag and nccl-tests, and event-driven health remediation (NVSentinel) that automatically cordons, drains, and reboots nodes upon XID, ECC, NVLink, or fabric faults."
optimizes:
  - stability
  - systems-throughput
evidence_tier: T3_production_adopted
aliases:
  - Cluster Burn-In
  - Pre-Flight NCCL/DCGM Gate
  - NVSentinel
  - Automated Node Remediation
  - Grey-Failure Quarantine
scale_regimes:
  - large
  - frontier
scaling_verdict: large-scale-only
trades_off: []
blast_radius: optimizer-loop
symptoms_addressed:
  - low-mfu
  - loss-spike
edges:
  requires: []
  synergizes_with:
    - autonomous-operator-and-research-agents
    - silent-data-corruption-and-straggler-mitigation
    - rdma-congestion-control-rail-fabrics
    - async-checkpointing-and-elastic-recovery
  conflicts_with: []
  evolved_from:
    - silent-data-corruption-and-straggler-mitigation
observations:
  - source_label: "MegaScale (Jiang et al., ByteDance, NSDI 2024)"
    date: "2024-02"
    scale:
      params_total: "175B dense (12,288 GPUs)"
      precision: "bf16"
    outcome: positive
    metric: "effective_training_time_and_mttr"
    delta: "Automated pre-flight diagnostics, straggler detection, and rapid unhealthy-node isolation helped sustain >90% effective training time ratio across 12K+ GPUs"
    notes: "Emphasizes catching bad hardware and slow optical links *before* launching gang-scheduled jobs rather than discovering them hours into training."
    source_url: "https://arxiv.org/abs/2402.15627"
    locator: "Section 4-5 (Fault Tolerance & Diagnostics)"
  - source_label: "NVIDIA NVSentinel (Open-Source GPU Cluster Health Remediation)"
    date: "2025-02"
    scale:
      params_total: "Kubernetes / GPU cluster fleets"
      precision: "bf16/fp8"
    outcome: positive
    metric: "automated_node_quarantine"
    delta: "Provided production event-driven monitoring of GPU XID errors, uncorrectable ECC, NVLink, and fabric events with automated cordon, drain, and remediation workflows for cloud-native AI clusters"
    notes: "Eliminates manual on-call ticket loops for repetitive GPU hardware faults."
    source_url: "https://github.com/NVIDIA/NVSentinel"
    locator: "README & health monitors"
assumptions:
  relies_on:
    - "Spare buffer nodes (typically 2%-5% fleet headroom) so cordoned nodes can be swapped immediately without stalling gang jobs"
    - "Structured telemetry collection (DCGM exporter, kernel dmesg/XID logs, IB/RoCE port counters, thermal sensors)"
    - "Fast lightweight pre-flight tests (< 60-120s) to avoid stalling gang-scheduled pod launches"
  why_it_stalled: "Over-aggressive remediation rules trigger false-positive node drains during benign driver hiccups (depleting spare pools), while overly shallow pre-flight tests miss 'grey failures' (thermal throttling, silent optical degradation, or intermittent SDC) that only emerge under sustained multi-hour FP8/BF16 Tensor Core load."
sources:
  - title: "NVIDIA NVSentinel — GPU Cluster Health Monitoring & Automated Remediation"
    url: "https://github.com/NVIDIA/NVSentinel"
    kind: repository
  - title: "MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs"
    url: "https://arxiv.org/abs/2402.15627"
    kind: paper
---

## Problem & Motivation

On a fresh 1,000–10,000 GPU cluster, **hardware follows a harsh bathtub curve**: bad DIMMs, loose NVLink bridges, overheating cold plates, flaky optical transceivers, and defective Tensor Cores (`SDC`) cluster heavily in early commissioning and silently poison gang-scheduled jobs. Every single unquarantined "lemon" node crashes—or slows down by 2×—*all* healthy peers waiting on NCCL collectives!

Rather than relying on reactive human Slack debugging at 3 AM, frontier labs run a **three-layer proactive shield**: (1) multi-day commissioning burn-in, (2) fast **pre-flight admission gates** before every job starts, and (3) continuous **automated remediation (`NVSentinel`)**.

## Mechanism & Clean-Room Architecture

1. **Multi-Day Commissioning Burn-In (Day 0):** Before admitting new nodes to production queues, run sustained synthetic stress suites (48–72 hours): high-power GEMM soak (`gpu_burn` / FP8+BF16 matmul determinism checks), full-node `dcgm diag -r 3/4`, PCIe/NVLink bandwidth matrix checks, and pairwise **cross-rack `nccl-tests`** to flush infant-mortality hardware failures out into vendor RMA queues.
2. **Pre-Flight Job Admission Gate (Every Job Launch, `< 2 min`):** A Slurm Prolog or Kubernetes init-container executes on the exact allocated gang before PyTorch starts:
   - Check `nvidia-smi` GPU count, ECC uncorrectable counters, clock speeds, and driver/CUDA version consistency across all nodes.
   - Run lightweight **`nccl-tests all_reduce_perf`** (e.g., 128 MB–1 GB) verifying every node meets minimum bus bandwidth threshold and flags slow stragglers *immediately*.
   - Run short checksummed BF16/FP8 GEMM parity test catching silent data corruption (`SDC`) before step 0.
3. **Continuous Automated Remediation (`NVSentinel`):** Daemon monitors stream **XID errors**, **uncorrectable ECC/Row-Remap failures**, **NVLink CRC drops**, and **RDMA link flaps** into a policy engine that automatically:
   - **Cordons** the node from new jobs.
   - **Marks healthy/drains** running workloads cleanly (triggering checkpoint flush if fatal XID allows).
   - **Executes tiered recovery:** GPU reset → full OS reboot → deep `dcgm diag` validation → auto-uncordon if clean, or **RMA ticket** if failed twice ("flapping" protection)!

```python
# Conceptual pre-flight gate policy checking per-node telemetry before releasing a gang job
# Double-bit ECC (48), row-remap failure (64), fallen off bus (79), NVLink/GSP fatal (92, 94, 95, 119, 120)
# Note: XID 63 is an informational ECC page-retirement / row-remap recording event (pending reboot), not a hard fatal fault.
FATAL_XIDS = {48, 64, 79, 92, 94, 95, 119, 120}

def evaluate_node_preflight(stats: dict, min_busbw_gbps: float, min_gemm_tflops: float) -> tuple[bool, str]:
    if stats["ecc_uncorrectable"] > 0 or stats["row_remap_failed"]:
        return False, "uncorrectable_ecc_or_row_remap"
    bad_xids = set(stats.get("recent_xids", [])) & FATAL_XIDS
    if bad_xids:
        return False, f"fatal_xid:{sorted(bad_xids)}"
    if stats["nccl_busbw_gbps"] < min_busbw_gbps:
        return False, f"slow_fabric:{stats['nccl_busbw_gbps']:.1f}GB/s"
    if stats["gemm_tflops"] < min_gemm_tflops:
        return False, f"thermal_or_clock_throttle:{stats['gemm_tflops']:.0f}TFLOPs"
    if not stats["gemm_checksum_match"]:
        return False, "sdc_detected"
    return True, "healthy"
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Flapping Nodes ("Silent Ping-Pong"):** A bad GPU passes idle reboot checks (`dcgm diag -r 1`) 30 minutes later, returns to the scheduling pool, and crashes the very next 4,096-GPU job! Always require **quarantine escalation**: after `>= 2` crashes within 24 hours, lock the node out of automatic uncordoning pending deep Level-3/4 soak + vendor RMA.
- **Software-Induced "Fake XIDs":** Certain fatal XIDs (e.g., `XID 31` MMU fault / illegal memory access) are usually **user-code CUDA bugs**, *not* broken GPUs! Never auto-cordon/RMA nodes on `XID 31`—you'll drain your entire healthy cluster in 10 minutes!
- **Timeout Skew on Massive Pre-Flights:** Running `dcgm diag -r 4` (20+ min) as a gang init container stalls 10K healthy GPUs waiting for one slow boot. Run deep diagnostics *only* on newly added/recovered nodes (asynchronously out of band), keeping job-launch pre-flights strictly under **60–120 seconds**.
- **Grey Failures Bypass Basic Checks:** Simple `nvidia-smi` + `ping` checks miss dirty fiber transceivers dropping throughput by 30%, cold-plate air bubbles throttling clocks after 10 minutes of 700W load, and single-bit HBM/Tensor Core flips. Include sustained load + checksum checks inside commissioning burn-in.
- **Fleet Spare-Pool Exhaustion:** Set a hard circuit breaker (e.g., stop auto-cordoning if `> 10%` of the cluster is quarantined within 1 hour), because a mass trigger almost always indicates a bad driver rollout or switch outage rather than simultaneous physical GPU death.

## Knobs & Hyperparameters

| Knob | Typical Range | Effect & Tuning Rule |
|---|---|---|
| `spare_node_ratio` | `2% – 5%` | Hot-standby nodes ready to swap immediately when NVSentinel drains a bad host. |
| `preflight_nccl_threshold` | `80% – 85%` of baseline | Catches grey-failure optics/PCIe downgrades without causing false-positive rejections. |
| `max_auto_drain_pct` | `<= 10% / hr` | Circuit breaker preventing software/driver bugs from emptying the entire cluster. |
| `flap_quarantine_limit` | `2` faults / `24h` | Stops zombie nodes from repeatedly re-entering production and poisoning runs. |
| `burn_in_duration` | `48 – 72 hrs` (new clusters) | Catches infant-mortality DIMM, NVLink, thermal, and optical defects pre-launch. |

## 100-Step Smoke Test

1. Inject a mock synthetic fault event (e.g., simulated fatal XID or artificially lowered `min_busbw_gbps` threshold on a single test node) into your staging queue.
2. Confirm the remediation controller **cordons, drains, logs the exact fault reason, and replaces the node** from spare pool without touching healthy peers or triggering the cluster-wide circuit breaker.
3. Verify your pre-flight job explicitly passes **`XID 31`** (user code bug) without quarantining the GPU!

## When NOT to Use

- Do **not** build heavy NVSentinel / Kubernetes drain pipelines for a single workstation or 1–2 rented cloud nodes—a simple manual `dcgm diag` + `nccl-tests` run once at provisioning suffices.
- Never run 30-minute `dcgm diag -r 4` inside every job restart prologue.
