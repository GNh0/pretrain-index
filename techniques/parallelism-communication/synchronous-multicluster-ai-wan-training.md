---
id: synchronous-multicluster-ai-wan-training
name: "Synchronous Multi-Cluster & Non-InfiniBand Frontier Fabric Scaling (AI WAN, Pathways, Vela, Trn2)"
hardware_backends: [cuda-multi-node, tpu, aws-trainium]
category: parallelism-communication
modalities:
  - modality-agnostic
era: 2022
summary: "Extends synchronous frontier pre-training beyond a single InfiniBand pod or datacenter using custom optical/WAN fabrics, multi-path transport protocols, virtualized RoCEv2 Ethernet, and non-NVIDIA custom interconnects — spanning Google Pathways multi-pod TPU/OCS, OpenAI GPT-4.5 on Microsoft Azure AI WAN + MRC, IBM Vela KVM/SR-IOV RoCEv2, and AWS Trainium2 NeuronLink UltraServers."
optimizes:
  - systems-throughput
  - stability
evidence_tier: T3_production_adopted
aliases:
  - Azure AI WAN
  - MRC Multi-Path Reliable Connected
  - Google Pathways Multi-DC
  - IBM Vela Virtualized RoCEv2
  - AWS Trn2 NeuronLink UltraServer
scale_regimes:
  - large
  - frontier
scaling_verdict: large-scale-only
trades_off: []
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - rdma-congestion-control-rail-fabrics
    - 5d-parallelism-topology-mapping
    - slice-granularity-elastic-training
    - diloco-and-low-comm-training
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Google Pathways (MLSys 2022) & Gemini 1.5 / 2.5 Multi-Pod TPU Training"
    date: "2025-07"
    scale:
      params_total: "Multiple 8,960-chip TPU v5p pods across multiple datacenters"
      precision: "bf16"
    outcome: positive
    metric: "multi_dc_parity_and_scaling"
    delta: "Linked multiple 4,096-chip TPU v4 pods (Gemini 1.5) and multiple 8,960-chip TPU v5p pods (Gemini 2.5) across datacenters over Jupiter DCN/WAN using single-controller gang-scheduled dataflow; Pathways achieved ~100% parity with rigid SPMD at 2,048 TPUs"
    notes: "Underlying TPU pods use 3D torus ICI with 3D-MEMS Optical Circuit Switches (OCS)."
    source_url: "https://arxiv.org/abs/2507.06261"
    locator: "Systems / Training Infrastructure Section"
  - source_label: "IBM Vela Cloud-Native Virtualized Training (arXiv:2407.05467, ASPLOS 2025)"
    date: "2024-07"
    scale:
      params_total: "50B decoder model on ~1,500 virtualized A100 GPUs"
      precision: "bf16"
    outcome: positive
    metric: "virtualization_overhead_and_throughput"
    delta: "<=5% end-to-end virtualization overhead vs bare metal (~80% of ideal throughput on a 50B decoder) using Linux KVM + SR-IOV + GPUDirect RDMA over RoCEv2 Ethernet"
    notes: "Tunings focused on 2-tier spine-leaf Clos ECMP hashing, QoS profiles, congestion control, and switch buffer thresholds."
    source_url: "https://arxiv.org/abs/2407.05467"
    locator: "Abstract & Evaluation"
  - source_label: "AWS Trainium2 UltraServer & Amazon Nova Technical Report (arXiv:2506.12103)"
    date: "2025-06"
    scale:
      params_total: "64 Trn2 chips per UltraServer (6 TB HBM, 83.2 PF dense / 332.8 PF sparse FP8)"
      precision: "fp8/bf16"
    outcome: positive
    metric: "scale_up_and_scale_out_bandwidth"
    delta: "185 TB/s aggregate HBM bandwidth per 64-chip NeuronLink domain with 12.8 Tbps EFAv3 scale-out networking across EC2 UltraClusters"
    notes: "Demonstrates non-NVIDIA/non-IB hyperscale architecture; internal Nova parameter counts and exact Trainium-vs-GPU split remain undisclosed."
    source_url: "https://arxiv.org/abs/2506.12103"
    locator: "System Overview (paired with AWS Trn2 specs)"
  - source_label: "OpenAI GPT-4.5 Research Preview (trained on Microsoft Azure AI supercomputers)"
    date: "2025-02"
    scale:
      params_total: "Frontier unsupervised-learning scale (exact params undisclosed)"
      precision: "bf16/fp8"
    outcome: positive
    metric: "multi_datacenter_frontier_training"
    delta: "Trained across Microsoft Azure AI supercomputers interconnected via Azure's dedicated optical AI WAN and Multi-Path Reliable Connected (MRC) transport protocol (packet spray, packet trimming, high-frequency telemetry)"
    notes: "Exact cluster size, GPU count, and cross-DC latency overhead remain undisclosed publicly."
    source_url: "https://openai.com/index/introducing-gpt-4-5/"
    locator: "Release post & Microsoft AI WAN disclosures"
assumptions:
  relies_on:
    - "Dedicated dark fiber / optical DWDM links or high-radix Ethernet/EFA fabrics with packet spraying and congestion control"
    - "Placement strategy mapping latency-sensitive TP/EP/CP collectives strictly inside local copper/NVLink/ICI/NeuronLink domains while pushing latency-tolerant DP/PP gradients across WAN or multi-pod links"
  why_it_stalled: "Single datacenter halls hit hard megawatt power and thermal ceilings (~100K-class GPU footprints), forcing frontier runs to span multiple buildings/campuses without degrading into fully asynchronous low-comm algorithms when strict synchronous scaling is desired."
sources:
  - title: "Pathways: Asynchronous Distributed Dataflow for ML (MLSys 2022)"
    url: "https://arxiv.org/abs/2203.12533"
    kind: paper
  - title: "Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities"
    url: "https://arxiv.org/abs/2507.06261"
    kind: paper
  - title: "The Infrastructure Powering IBM's Gen AI Model Development (Vela)"
    url: "https://arxiv.org/abs/2407.05467"
    kind: paper
  - title: "The Amazon Nova Family of Models: Technical Report and Model Card"
    url: "https://arxiv.org/abs/2506.12103"
    kind: paper
  - title: "Introducing GPT-4.5 (OpenAI)"
    url: "https://openai.com/index/introducing-gpt-4-5/"
    kind: blog
---

## Mechanism

Once training jobs exceed a single building's power envelope or leave InfiniBand clusters behind, collective latency, switch hash polarization, and virtualization overhead dominate step time. Frontier labs solved this with four complementary architectural patterns:

1. **Hierarchical Placement (Fast Intra-Domain, Tolerant Inter-DC):**
   - Bind ultra-chatty collectives (**TP, EP All-to-All, Ulysses CP**) strictly within high-bandwidth local domains: TPU **ICI 3D Torus** (`4,096–9,216` chips), NVLink 5 (`72` GPUs), or **AWS Trn2 NeuronLink** (`64` chips, `185 TB/s` aggregate HBM BW).
   - Map bandwidth-amortized collectives (**DP gradient AllReduce / HSDP**, **PP activations**) onto **multi-pod DCN / WAN** links (`12.8 Tbps EFAv3`, **Jupiter OCS**, or **Azure AI WAN**).
2. **Multi-Path Packet Spraying & Trimming (RoCEv2 / AI WAN MRC):**
   - Eliminates single-path ECMP elephant-flow collisions via per-packet spraying across optical spine paths, packet trimming / ECN fast-feedback, and high-frequency telemetry (e.g., **MRC** across Azure AI superfactories).
3. **Single-Controller Multi-Pod Dataflow (Google Pathways):**
   - Decouples control plane from data plane so a single controller gang-schedules computations across multiple TPU pods in separate datacenters while supporting live slice-granularity elasticity (`slice-granularity-elastic-training`).
4. **Low-Overhead Virtualized RoCEv2 (IBM Vela):**
   - Combines **Linux KVM + SR-IOV + GPUDirect RDMA** over 2-tier Clos RoCEv2 Ethernet with tuned ECMP hashing, QoS priority queues, and switch buffer thresholds to keep cloud-native virtualization overhead at **`<= 5%`**.

## Minimal Clean-Room Pseudocode

```python
def build_hierarchical_placement_plan(
    domain_size: int,       # e.g., 64 (Trn2 NeuronLink), 72 (NVL72), or 8960 (TPU v5p pod)
    num_domains: int,       # e.g., 4 pods / buildings bridged by DCN or AI WAN
    global_batch_tokens: int,
    tp_size: int,
    ep_size: int,
    pp_size: int,
):
    """
    Validates that latency-sensitive collectives stay inside a fast local domain
    while only DP/PP traverse slower inter-pod / AI WAN optical links.
    """
    intra_group = tp_size * ep_size
    assert intra_group <= domain_size, (
        f"TP*EP ({intra_group}) exceeds fast local domain ({domain_size}); "
        "crossing WAN with TP or EP All-to-All collapses MFU."
    )
    dp_local = domain_size // intra_group
    dp_wan = num_domains  # HSDP / outer DP replica reduction overlapped with backward
    return {
        "intra_domain_mesh": (tp_size, ep_size, dp_local),
        "inter_dc_wan_mesh": (pp_size, dp_wan),
        "tokens_per_wan_sync": global_batch_tokens,
    }
```

## Hyperparameter Knobs & Safe Defaults

- **Latency hiding requirement:** Cross-DC WAN RTT (`~0.5–5 ms` per 100 km) must be hidden behind full-backward overlap (`ReduceScatter`/`AllReduce` bucketed from final layer backward) or **large global batch sizes** / **micro-batch accumulation**.
- **Switch/NIC tuning (RoCEv2):** Enable E-ECMP/packet spraying, isolate PFC/QoS traffic classes, and disable aggressive rate-collapse loops where deep-buffer spines are deployed (`rdma-congestion-control-rail-fabrics`).
- **When to switch to async low-comm:** Once inter-DC RTT or bandwidth cap makes single-step overlapped DP `> 10–15%` of step time, transition from synchronous multi-cluster training to `diloco-and-low-comm-training` (`H = 50–500` local steps).

## 100-Step Smoke Test

- Run a **ring/all-reduce bandwidth ladder** inside 1 domain vs across 2 domains before launching training: measure achieved goodput as `%` of optical line rate across payload sizes `1 MB → 1 GB`.
- On a 100-step dry run of the target model, compare `step_time_2_domains / step_time_1_domain`: synchronous weak-scaling efficiency should stay `>= 0.90` once DP bucketing overlaps backward compute.
- Log per-link packet drops, PFC pause frames, and ECN marks every 10 steps — any sustained drop spike on a single link signals ECMP hash polarization or a failing optic transceiver.

## Tradeoffs, Failure Modes & Scale Behavior

- **Blast radius of a single fiber cut or optic flap:** Synchronous multi-DC jobs stall globally on any inter-DC link degradation unless paired with `slice-granularity-elastic-training` or checkpointless quorum failover.
- **Disclosed gaps:** Exact GPU counts, inter-site distances, and step-time overhead for OpenAI's GPT-4.5 Azure AI WAN run and Amazon Nova's Trainium-vs-GPU training mix are proprietary and undisclosed publicly.
- **Hardware heterogeneity cost:** Non-NVIDIA fabrics (TPU v5p/v7, Trainium2) deliver strong TCO/perf-per-watt inside homogeneous pods, but require compiler/kernel co-design (`Pallas`/`NKI`) rather than drop-in CUDA/NCCL stacks.
