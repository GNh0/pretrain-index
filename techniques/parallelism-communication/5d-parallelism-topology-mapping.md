---
id: 5d-parallelism-topology-mapping
name: "Multi-Dimensional (4D/5D) Parallelism Hardware Topology Mapping"
hardware_backends: [cuda-multi-node]
category: parallelism-communication
modalities:
  - modality-agnostic
era: 2024
summary: "Maps communication-intensity-ordered parallelism axes (TP/SP, CP, EP, PP, DP/FSDP) onto the physical cluster interconnect hierarchy—keeping high-volume collective axes inside intra-node NVLink/NVSwitch domains, P2P PP across adjacent spine hops, and DP/FSDP along rail-optimized InfiniBand/RoCEv2 fabrics."
optimizes:
  - systems-throughput
evidence_tier: T3_production_adopted
aliases:
  - 5D Parallelism
  - 4D Parallelism
  - DeviceMesh Placement
  - Rail-Aware Parallelism
  - Interconnect Hierarchy Mapping
scale_regimes:
  - large
  - frontier
scaling_verdict: large-scale-only
trades_off: []
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
  - oom-activation-memory
edges:
  requires:
    - tensor-sequence-parallelism
    - zero-fsdp-sharding
  synergizes_with:
    - pipeline-parallelism-1f1b-interleaved
    - pipeline-parallelism-zero-bubble-dualpipe
    - context-parallelism-ring-ulysses
    - expert-parallelism-deepep
    - rdma-congestion-control-rail-fabrics
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "The Llama 3 Herd of Models (Meta, 2024)"
    date: "2024-07"
    scale:
      params_total: "405B dense (16,384 H100 GPUs)"
      tokens: "15.6T"
      seq_len: "8192-131072"
      precision: "bf16"
    outcome: positive
    metric: "mfu_and_cluster_utilization"
    delta: "4D parallelism (TP=8 intra-node NVLink, CP=1..16 during long-context, PP=16, DP/FSDP outer) mapped onto rail-optimized RoCE/IB sustained ~38%-43% MFU on 405B dense at 16K H100s"
    notes: "Llama 3 explicitly tuned micro-batch size, virtual pipeline stages, and non-uniform PP splits to balance memory vs bubble overhead across RoCEv2 and InfiniBand clusters."
    source_url: "https://arxiv.org/abs/2407.21783"
    locator: "Section 3.3.2, Table 4"
  - source_label: "MegaScale (Jiang et al., ByteDance, NSDI 2024)"
    date: "2024-02"
    scale:
      params_total: "175B dense (12,288 GPUs)"
      precision: "bf16"
    outcome: positive
    metric: "mfu"
    delta: "Co-designing 3D parallelism placement with network topology and overlapping comm/compute achieved 55.2% MFU at 12,288 GPUs"
    notes: "Demonstrated that misplacing high-frequency collectives across spine links dominates tail latency at 10K+ GPU scale."
    source_url: "https://arxiv.org/abs/2402.15627"
    locator: "Section 3-4, Table 1-2"
  - source_label: "Hugging Face Ultra-Scale Playbook (2025)"
    date: "2025-02"
    scale:
      params_total: "1B-405B+ reference sizing recipes"
      precision: "bf16/fp8"
    outcome: positive
    metric: "engineering_placement_guide"
    delta: "Codified the canonical innermost-to-outermost DeviceMesh ordering (TP -> CP -> EP -> PP -> DP/FSDP) to minimize cross-switch congestion"
    notes: "Documents exact bandwidth-per-byte ratios and memory trade-offs across dense and sparse MoE topologies."
    source_url: "https://huggingface.co/spaces/nanotron/ultrascale-playbook"
    locator: "Chapter 5: 5D Parallelism"
assumptions:
  relies_on:
    - "Cluster scheduler exposes exact physical rack/switch/rail placement (topology-aware gang scheduling)"
    - "Intra-node interconnect (NVLink/NVSwitch) delivers roughly 10×-20× higher per-GPU bandwidth than inter-node NICs"
    - "World size factors cleanly into TP × CP × EP × PP × DP"
  why_it_stalled: "There is no universal optimal tuple: optimal 5D settings shift abruptly with model architecture (dense vs fine-grained MoE), sequence length (4K vs 128K), batch size, and HBM capacity (80GB vs 192GB+), requiring analytical roofline sweeps per hardware generation."
sources:
  - title: "The Llama 3 Herd of Models"
    url: "https://arxiv.org/abs/2407.21783"
    kind: report
  - title: "MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs"
    url: "https://arxiv.org/abs/2402.15627"
    kind: paper
  - title: "Hugging Face Ultra-Scale Playbook"
    url: "https://huggingface.co/spaces/nanotron/ultrascale-playbook"
    kind: docs
---

## Problem & Motivation

Every frontier pre-training framework composes up to five orthogonal parallelism axes: **Tensor/Sequence Parallelism (`TP/SP`)**, **Context Parallelism (`CP`)**, **Expert Parallelism (`EP`)**, **Pipeline Parallelism (`PP`)**, and **Data/Sharded-Data Parallelism (`DP/FSDP/ZeRO`)**. Yet choosing the *sizes* of those axes is only half the problem: **rank-to-physical-GPU ordering** matters just as much. Placing `TP=8` across two nodes instead of inside one NVLink island—or scattering `EP` `All-to-All` ranks across an oversubscribed spine—can collapse MFU by **2×–5×** with zero code errors.

## Mechanism & Clean-Room Architecture

Order parallelism axes from **highest communication frequency and latency sensitivity (innermost, contiguous fast links)** to **most overlap-tolerant / lowest frequency (outermost, slower links)**:

```text
Innermost (NVLink / NVSwitch, 900–1,800 GB/s/GPU, ~1 µs)
  1. TP / SP     — 2 blocking All-Reduce / (AG+RS) per Transformer layer
  2. CP (Ulysses) — All-to-All QKV/O across heads (intra-node) or Ring KV (inter-node)
  3. EP          — MoE token dispatch/combine All-to-All (intra-node NVLink or IB with DeepEP)
  4. PP          — Small point-to-point activation transfers between adjacent racks/stages
  5. DP / FSDP   — Largest total bytes, but once per step & heavily overlapped across rails
Outermost (Rail-optimized InfiniBand / RoCEv2, 50–100 GB/s/GPU/rail)
```

Notice the critical nuance for **rail-optimized fabrics**: each GPU `k` (`0..7`) on every node connects directly to rail switch `k`. Therefore, an `FSDP`/`DP` group made of ranks with the *same local GPU index `k`* across nodes enjoys single-hop, contention-free communication, matching PyTorch `DeviceMesh` outermost-dimension striding automatically!

```python
from torch.distributed.device_mesh import init_device_mesh

def build_5d_mesh(world_size: int, dp: int, pp: int, ep: int, cp: int, tp: int):
    """Canonical outer-to-inner 5D DeviceMesh ordering so TP/CP/EP stay on fast local fabrics."""
    assert dp * pp * ep * cp * tp == world_size, "World size mismatch"
    # Outer dimension (dp) strides across nodes on the SAME local GPU rail!
    # Inner dimensions (ep, cp, tp) pack contiguously inside NVLink/NVSwitch hosts (or tight IB EP islands).
    mesh = init_device_mesh(
        "cuda",
        (dp, pp, ep, cp, tp),
        mesh_dim_names=("dp", "pp", "ep", "cp", "tp"),
    )
    # Example sanity check: verify TP fits strictly within a single host
    assert tp <= 8, f"TP={tp} crosses single-node 8-GPU NVLink domain (check GB200 NVL72 if intentional)"
    return mesh
```

For **MoE models**, `EP` often *replaces* `TP` on the routed FFN layers (attention uses `TP` or `DP`/MLA replication while experts shard across `EP` within NVLink or dedicated IB NVLink-bridged domains as in DeepSeek-V3's `EP=64` across 8 nodes).

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Scheduler Topology Ignorance:** Kubernetes/Slurm gang schedulers that assign nodes randomly scatter `PP` neighbors across core spine switches and break rail alignment for `DP`. Always request topology hints (e.g., Slurm `--switches=1` or NVSwitch-domain labels / topology blocks).
- **Mixing `TP` and `EP` Unwisely:** Setting `TP=8` *and* `EP=8` on an 8-GPU node forces `EP` `All-to-All` onto inter-node links if they don't fold onto the same ranks. Modern MoE stacks use `TP=1` (with MLA or GQA+SP) + `EP=8..64` *or* `EP` sharing the NVLink domain with attention `TP`.
- **Oversized `PP` at Small Global Batch:** Increasing `PP` reduces parameter memory per GPU but shrinks `global_batch_tokens / (dp * seq_len)` micro-batches per DP rank, inflating pipeline bubbles above 30%.
- **Long-Context Mid-Training Pivot:** A topology optimal at `S=4K` (`CP=1`) often OOMs at `S=128K`. Pre-plan a seamless resharding switch (`CP=1 -> CP=8/16`, lowering `DP` proportionally) so `DP * CP` stays constant (`in-memory-p2p-and-unified-checkpointing`).
- **NVL72 Domain Shift (Blackwell GB200):** On 72-GPU scale-up racks, the "intra-node" NVLink rule widens from `8` GPUs to `72` GPUs—allowing larger `EP` or `TP` without touching IB/RoCEv2!

## Knobs & Hyperparameters

| Knob | Typical Range (8-GPU H100 Node) | Effect & Tuning Rule |
|---|---|---|
| `tp_size` | `1, 2, 4, 8` | Never exceed NVLink domain (`8` on H100/B200 HGX, up to `72` on GB200 NVL72). Keep lowest `TP` that fits activations/weights. |
| `cp_size` | `1` (`<=8K`), `2 – 16` (`32K–1M`) | Increase only when single-GPU attention activations OOM or step latency demands it. |
| `ep_size` | `8 – 64` (MoE only) | Keep `<= 8` for standard IB; scale up to `64` only with fused overlap (`DualPipe` + `DeepEP`). |
| `pp_size` | `1` (`<=30B`), `4 – 16` (`70B–671B`) | Introduce only when `TP * FSDP` leaves insufficient batch or hits cross-node `All-Gather` stalls. |
| `dp_hsdp_shard` | `dp_size` (full ZeRO-3) or `dp/8..dp/64` | Hybrid Sharded DP (HSDP) limits FSDP `All-Gather` to fast local pods while replicating across pods. |

## 100-Step Smoke Test

1. Print `(global_rank, hostname, local_gpu_id, tp_rank, cp_rank, pp_rank, dp_rank)` for the first 32 ranks and confirm all ranks sharing `(dp, pp, cp)` lie on the **same `hostname`**, while ranks sharing `(pp, cp, tp)` share the **same `local_gpu_id`** (rail-aligned).
2. Run a 20-step isolated roofline probe verifying `TP` `All-Reduce` bus bandwidth hits >70% of NVLink peak and `DP` `All-Reduce` / `Reduce-Scatter` hits >60% of NIC peak.
3. Sweep 3–4 candidate `(tp, cp, pp, dp)` tuples with identical global batch tokens for 20 steps each and pick the highest sustained `tokens/s/GPU`.

## When NOT to Use

- Do **not** blindly copy a 16K-GPU 5D config (`TP=8, PP=16`) onto a 16-GPU or 64-GPU run—start from pure `FSDP2` (`TP=1, PP=1, CP=1`) and add one dimension at a time only when memory or measured communication ceilings force you to.
- Avoid `CP > 1` for short sequences (`<= 4K–8K`) where ring/Ulysses communication latency dwarfs attention compute.
