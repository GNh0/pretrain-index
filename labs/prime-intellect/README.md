---
id: prime-intellect
name: Prime Intellect
region: Global
openness: hybrid
last_verified: "2026-12-23"
primary_accelerators: [NVIDIA H100, NVIDIA H200, NVIDIA B200]
interconnects:
  - Public internet (INTELLECT-1)
  - NVLink and InfiniBand (Mega MoE benchmarks)
flagship_models:
  - INTELLECT-1 (2024)
  - INTELLECT-2 (2025)
  - INTELLECT-3 (2025)
  - INTELLECT-4 (2026)
  - INTELLECT-5-mini (2026)
summary: Prime Intellect trained across independent sites with DiLoCo, built an asynchronous RL stack, then returned to pre-training from scratch with agents running experiments and coordinating cluster recovery.
hardware_fleet:
  - cluster_or_fleet: INTELLECT-1 volunteer and sponsored nodes
    accelerators: NVIDIA H100
    scale: Up to 14 eight-GPU nodes simultaneously across five countries
    interconnect: Internet between nodes
    frameworks: [prime-diloco, FSDP2, DiLoCo]
    models: [INTELLECT-1]
    evidence_tier: T3_production_adopted
  - cluster_or_fleet: INTELLECT-3 post-training
    accelerators: NVIDIA H200
    scale: 512 GPUs across 64 nodes
    interconnect: Fabric unspecified in release
    frameworks: [prime-rl]
    models: [INTELLECT-3]
    evidence_tier: T3_production_adopted
  - cluster_or_fleet: INTELLECT-4 reinforcement learning
    accelerators: NVIDIA B200
    scale: 456 GPUs
    interconnect: Fabric unspecified in release
    frameworks: [Model Factory, prime-rl]
    models: [INTELLECT-4]
    evidence_tier: T3_production_adopted
  - cluster_or_fleet: INTELLECT-5-mini pre-training
    accelerators: NVIDIA H100
    scale: 1,024 GPUs
    interconnect: Undisclosed
    frameworks: [Undisclosed training framework]
    models: [INTELLECT-5-mini]
    evidence_tier: T3_production_adopted
signature_techniques:
  - diloco-and-low-comm-training
  - decentralized-elastic-mesh-opendiloco
  - async-checkpointing-and-elastic-recovery
  - bpb-and-scaling-ladder-evals
  - autonomous-operator-and-research-agents
  - contamination-filtered-checkpoint-perplexity-eval
  - fused-distributed-load-balancing-moe-kernel
recipes: []
sources:
  - title: "INTELLECT-1 Technical Report"
    url: https://arxiv.org/abs/2412.01152
    kind: paper
  - title: "INTELLECT-1 Release: The First Globally Trained 10B Parameter Model"
    url: https://www.primeintellect.ai/blog/intellect-1-release
    kind: blog
  - title: "prime-diloco"
    url: https://github.com/PrimeIntellect-ai/prime-diloco
    kind: repository
  - title: "INTELLECT-2 Release: The First 32B Parameter Model Trained Through Globally Distributed Reinforcement Learning"
    url: https://www.primeintellect.ai/blog/intellect-2-release
    kind: blog
  - title: "INTELLECT-3: A 100B+ MoE trained with large-scale RL"
    url: https://www.primeintellect.ai/blog/intellect-3
    kind: blog
  - title: "INTELLECT-4"
    url: https://www.primeintellect.ai/blog/intellect-4
    kind: blog
  - title: "prime-rl: Async RL Training at Scale"
    url: https://github.com/PrimeIntellect-ai/prime-rl
    kind: repository
  - title: "Prime Agent: A Self-Improving RLM Harness"
    url: https://github.com/PrimeIntellect-ai/prime-agent
    kind: repository
  - title: "nano-rlm"
    url: https://github.com/PrimeIntellect-ai/nano-rlm
    kind: repository
  - title: "Fusing Distributed Load Balancing Inside Mega MoE Kernel"
    url: https://www.primeintellect.ai/blog/fused-load-balancing-mega-moe
    kind: blog
  - title: "INTELLECT-5-mini: Automating Pretraining Research"
    url: https://www.primeintellect.ai/blog/pretraining-intellect-5-mini
    kind: blog
  - title: "UncheatableEval-2026-10"
    url: https://huggingface.co/datasets/Jellyfish042/UncheatableEval-2026-10
    kind: docs
---

## Hardware Fleet & Cluster Topology

**INTELLECT-1** trained a 10B model on 1T tokens across three continents with up to 112 concurrent H100s. FSDP2 sharded work locally. After 100 inner steps (about 38 minutes), sites exchanged int8 pseudo-gradients for a DiLoCo outer update. Prime reports 83% compute utilization across continents and 96% for the US-only configuration. These figures measure the distributed training setup and cannot be compared directly to the later goodput figure.

## Niche & Signature Pre-Training Techniques

- **INTELLECT-2** moved distributed work to asynchronous reinforcement learning on QwQ-32B. In `prime-rl`, SHARDCAST distributed policy weights to rollout workers and TOPLOC checked their outputs.
- **INTELLECT-3** used supervised fine-tuning and RL on the 106B GLM 4.5 Air base. **INTELLECT-4** used DeepSeek-V4-Flash as its base and trained for recursive tool use with Prime Agent. The 456 B200s above cover the RL phase. The separate `nano-rlm` harness illustrates persistent Python state and delegation to subagents.
- **INTELLECT-5-mini** returned to training from scratch. Three researchers worked with agents on a ladder of model sizes and token budgets. Agents implemented experiments, tuned controls and optimized most custom kernels. The [model dossier](models/intellect-5-mini.md) separates raw loss predictions from observed EMA matches on filtered UncheatableEval documents.
- **Mega MoE** addresses a different bottleneck. After routing, the kernel shares hot experts across local GPUs while tokens can travel between nodes. Prime measured this on layer replays with DeepSeek-V4-Flash routing. Those benchmarks establish neither adoption nor speedup in INTELLECT-5-mini.

## Operational Reliability & Failure Lessons

In `prime-diloco`, heartbeats let the global group resize independently of local groups. Asynchronous checkpoints reduce time spent waiting on storage. For INTELLECT-5-mini, an operator agent monitored device health and training metrics, coordinated evaluations and managed recovery. Prime reports **91.6% goodput over 5.5 days with zero human infrastructure interventions**. The report gives no fault count or comparison with a human-operated run.

## Disclosure Boundaries

The run descriptions are first-party production reports. Public RL frameworks and agent harnesses document capabilities, but do not identify the pre-training runtime or operator implementation. Prime announced a forthcoming technical report. The announcement leaves the detailed architecture, optimizer, corpus mixture, cluster fabric and weight release schedule open.
