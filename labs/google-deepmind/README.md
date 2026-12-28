---
id: google-deepmind
name: Google DeepMind
region: United States / United Kingdom
openness: hybrid
primary_accelerators:
  - Google TPU v4
  - Google TPU v5e
  - Google TPU v5p
  - Google TPU v6e (Trillium)
  - Google TPU v7 (Ironwood / TPU7x)
  - Google TPU 8t / 8i / 8tx / 8i Max (8th Generation)
interconnects:
  - Optical ICI (3D-MEMS OCS)
  - 3D Torus / 2D Torus
  - Virgo Network (TPU 8t)
  - Boardfly Topology (TPU 8i, 19.2 Tb/s ICI)
  - Jupiter DCN / WAN (MEMS OCS Spine)
  - RDMA (Ironwood host-bypass)
flagship_models:
  - Chinchilla 70B (2022)
  - PaLM 540B (2022)
  - PaLM 2 (2023)
  - Gemini 1.0 / 1.5 (2023–2024)
  - AlphaFold 3 (2024)
  - Gemma 1 / 2 / 3 / 3n (2024–2025)
  - Genie 1 / 2 / 3 (2024–2025)
  - Gemini 2.5 Pro / Flash (2025)
  - Gemini 3 Pro / Deep Think (2025–2026)
  - Veo 2 / 3 / 3.1 (2024–2026)
  - Gemini 3.1–3.8 Flash / Pro / Live (2026)
  - Gemma 4 E2B / E4B / 12B / 26B-A4B / 31B (2026)
  - DiffusionGemma 26B MoE (2026)
  - Genie 4 (2026)
  - Gemini 4 Argon / Carbon / Hydrogen / Neon / Live (2026)
  - Gemini Titanium & Gemini Helium (Dec 2026)
summary: Vertical full-stack TPU co-designer scaling from TPU v4–v7 (Ironwood) to 8th-gen TPU 8t/8i/8tx/8i Max (Virgo Network, Boardfly), running JAX, Pathways, and MaxText across 8K-chip MoE and 14M-token CP runs while shipping Gemma 4, DiffusionGemma, Genie 4, and Gemini 4.
hardware_fleet:
  - cluster_or_fleet: TPU v4 Pods (Optical 3D Torus)
    accelerators: Google TPU v4 (275 TFLOPs BF16, 32 GiB HBM2/chip, 1,200 GB/s BW; 128x128 MXU x2 TensorCores x4 MXUs/core + SparseCores)
    scale: 4,096 chips/pod (PaLM 540B used 6,144 via 2x3,072; Gemini 1.5 used multiple 4,096-chip pods; Gemma 3 12B used 6,144; Gemma 4 12B used 12,288)
    interconnect: Optical ICI with 3D-MEMS Optical Circuit Switches (OCS) in reconfigurable 3D torus; Jupiter DCN cross-pod
    frameworks:
      - JAX / XLA
      - Pathways
      - GSPMD
    models:
      - Chinchilla 70B
      - PaLM 540B
      - Gemini 1.0
      - Gemini 1.5
      - Gemma 2 9B
      - Gemma 3 12B
      - Gemma 4 12B
      - AlphaFold 3
    evidence_tier: T3_production_adopted
  - cluster_or_fleet: TPU v5e Pods
    accelerators: Google TPU v5e (197 TFLOPs BF16, 16 GiB HBM, 819 GB/s BW, 128x128 MXU, 1 TensorCore / 4 MXUs, 0 SparseCores)
    scale: 256 chips/pod (Gemma 2 2B and Gemma 3 1B used 512 across 2 pods; Gemma 3 4B used 2,048 across slices)
    interconnect: 400 GB/s bidir ICI/chip in 2D torus + Jupiter DCN
    frameworks:
      - JAX / XLA
      - Pathways
      - MaxText
    models:
      - Gemini 1.0 Nano
      - Gemma 1 2B / 7B
      - Gemma 2 2B
      - Gemma 3 1B / 4B
    evidence_tier: T3_production_adopted
  - cluster_or_fleet: TPU v5p Multi-Pod Frontier Fleet
    accelerators: Google TPU v5p (459 TFLOPs BF16, 95 GiB usable HBM / 96 GiB physical, 2,765 GB/s BW, 128x128 MXU, 2 TensorCores x 4 MXUs)
    scale: 8,960 chips/pod (6,144 max single Cloud TPU job; multiple 8,960-chip pods across datacenters for Gemini 2.5; 6,144 chips for Gemma 2/3 27B)
    interconnect: 1,200 GB/s ICI (4,800 Gbps/chip) 3D torus + 3D-MEMS OCS + multi-datacenter Pathways DCN
    frameworks:
      - JAX / XLA
      - Pathways (slice-elasticity + remote Python)
      - GSPMD
      - Orbax
    models:
      - Gemini 2.5 Pro / Flash
      - Gemma 2 27B
      - Gemma 3 27B
    evidence_tier: T3_production_adopted
  - cluster_or_fleet: TPU v6e (Trillium) Fleet
    accelerators: Google TPU v6e (918 TFLOPs BF16, 32 GiB HBM / 31.25 GiB usable, 1,638 GB/s BW, 256x256 MXU, 1 TensorCore x 2 MXUs)
    scale: 256 chips/pod (Gemma 4 E2B used 4,096 chips; E4B & 26B-A4B used 6,144; 31B used 10,240 across slices)
    interconnect: 800 GB/s ICI per chip in 2D torus + Jupiter DCN
    frameworks:
      - JAX / XLA
      - MaxText
      - Pallas
      - Qwix
    models:
      - Gemma 4 E2B / E4B / 26B-A4B / 31B
      - Mainstream training & serving fleet
    evidence_tier: T3_production_adopted
  - cluster_or_fleet: TPU v7 (Ironwood / TPU7x) Pods
    accelerators: Google TPU v7 (4,614 TFLOPs FP8 / 2,307 TFLOPs BF16, 192 GiB HBM3E, 7,380 GB/s BW, 256x256 MXU + native FP8, 2 TensorCores, 4 SparseCores)
    scale: Up to 9,216 chips/pod (42.5 exaflops FP8, 1.69 PiB / ~1.90 PB decimal HBM3E/pod); 8,192-chip single-ICI-domain DeepSeek-V3 MoE benchmarks published (Nov–Dec 2026)
    interconnect: 1,200 GB/s bidir ICI/chip + 3D-MEMS OCS in 3D torus + 100 Gbps DCN/chip + host-bypass RDMA
    frameworks:
      - JAX / XLA
      - Pathways
      - Pallas
      - MaxText
    models:
      - DeepSeek-V3 671B MoE Ironwood benchmarks (T3)
      - Qwen 3.5 397B MoE playbook (T3)
      - Gemini 3 Pro / Deep Think (deployment mapping T4)
    evidence_tier: T3_production_adopted
  - cluster_or_fleet: 8th-Generation TPU Portfolio (TPU 8t, 8i, 8tx, 8i Max)
    accelerators: Specialized training (TPU 8t, 121 EF FP4/superpod, 2 PB shared HBM), inference (TPU 8i, 288 GB HBM, 384 MB SRAM), confidential inference (TPU 8tx), and high-density massive-context (TPU 8i Max)
    scale: TPU 8t scales to 9,600 chips/superpod (announced Apr 22, 2026); TPU 8tx & 8i Max announced Nov 9, 2026 (pod counts undisclosed)
    interconnect: 3D torus ICI + Virgo Network scale-out DCN (TPU 8t, flat 2-layer non-blocking, up to 4× DCN BW, 40% lower latency, >134K chips/fabric); Boardfly topology (TPU 8i, 19.2 Tb/s ICI, >50% reduction in max network diameter)
    frameworks:
      - JAX / XLA
      - Pathways
    models:
      - Next-generation Gemini & agentic workloads (exact model-to-chip mapping undisclosed)
    evidence_tier: T3_production_adopted
signature_techniques:
  - chinchilla-isoflop-scaling
  - parallel-transformer-blocks
  - z-loss
  - batch-skipping-and-checkpoint-rollback
  - span-corruption-and-ul2-denoising
  - multilingual-temperature-sampling-unimax
  - logit-softcapping
  - qk-norm
  - sandwich-ln-and-peri-ln
  - zero-centered-rmsnorm
  - sliding-window-and-hybrid-local-global-attention
  - partial-rope-fractional-rotation
  - cross-layer-kv-sharing-yoco-cla
  - multi-token-prediction
  - pretraining-logit-distillation
  - late-stage-qat-paretoq-cooldown
  - nested-elastic-supernet-pretraining
  - per-layer-embeddings-ple
  - slice-granularity-elastic-training
  - context-parallelism-ring-ulysses
  - diloco-and-low-comm-training
  - masked-diffusion-lm-pretraining
  - silent-data-corruption-and-straggler-mitigation
  - in-memory-p2p-and-unified-checkpointing
  - all-atom-pairformer-biomolecular-pretraining
  - alphagenome-regulatory-genomics-pretraining
  - action-conditioned-world-models-genie
  - long-horizon-memory-world-models
recipes:
  - chinchilla-stack
  - palm-2022-stack
  - gemma-3-stack
  - gemma-4-stack
  - alphafold-3-stack
sources:
  - title: Training Compute-Optimal Large Language Models (Chinchilla)
    url: https://arxiv.org/abs/2203.15556
    kind: paper
  - title: Pathways — Asynchronous Distributed Dataflow for ML
    url: https://arxiv.org/abs/2203.12533
    kind: paper
  - title: PaLM — Scaling Language Modeling with Pathways
    url: https://arxiv.org/abs/2204.02311
    kind: paper
  - title: TPU v4 — An Optically Reconfigurable Supercomputer for Machine Learning
    url: https://arxiv.org/abs/2304.01433
    kind: paper
  - title: PaLM 2 Technical Report
    url: https://arxiv.org/abs/2305.10403
    kind: paper
  - title: DiLoCo — Distributed Low-Communication Training of Language Models
    url: https://arxiv.org/abs/2311.08105
    kind: paper
  - title: Gemini — A Family of Highly Capable Multimodal Models
    url: https://arxiv.org/abs/2312.11805
    kind: paper
  - title: Genie — Generative Interactive Environments
    url: https://arxiv.org/abs/2402.15391
    kind: paper
  - title: Gemini 1.5 — Unlocking Multimodal Understanding Across Millions of Tokens
    url: https://arxiv.org/abs/2403.05530
    kind: paper
  - title: Gemma — Open Models Based on Gemini Research and Technology
    url: https://arxiv.org/abs/2403.08295
    kind: paper
  - title: Accurate Structure Prediction of Biomolecular Interactions with AlphaFold 3
    url: https://doi.org/10.1038/s41586-024-07487-w
    kind: paper
  - title: Gemma 2 — Improving Open Language Models at a Practical Size
    url: https://arxiv.org/abs/2408.00118
    kind: paper
  - title: Streaming DiLoCo with Overlapping Communication
    url: https://arxiv.org/abs/2501.18512
    kind: paper
  - title: Gemma 3 Technical Report
    url: https://arxiv.org/abs/2503.19786
    kind: paper
  - title: "Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities"
    url: https://arxiv.org/abs/2507.06261
    kind: paper
  - title: Decoupled DiLoCo for Resilient Distributed Pre-training
    url: https://arxiv.org/abs/2604.21428
    kind: paper
  - title: Gemma 4 Technical Report
    url: https://arxiv.org/abs/2607.02770
    kind: paper
  - title: Gemma 4 Launch Announcement (Apr 2026)
    url: https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/
    kind: blog
  - title: Introducing Gemma 4 12B (Unified Encoder-Free, Jun 2026)
    url: https://blog.google/innovation-and-ai/technology/developers-tools/introducing-gemma-4-12b/
    kind: blog
  - title: "DiffusionGemma: 4x Faster Text Generation (Jun 2026)"
    url: https://blog.google/innovation-and-ai/technology/developers-tools/diffusion-gemma-faster-text-generation/
    kind: blog
  - title: DiffusionGemma Developer Guide (Jun 2026)
    url: https://developers.googleblog.com/diffusiongemma-the-developer-guide/
    kind: blog
  - title: Gemini 3.1 Pro Announcement (Feb 2026)
    url: https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-3-1-pro/
    kind: blog
  - title: Introducing Gemini 4 Argon (Oct 2026)
    url: https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-4-argon/
    kind: blog
  - title: A Team of Gemini 4 Argon Agents Beats Minecraft
    url: https://arxiv.org/abs/2610.22319
    kind: paper
  - title: Introducing Gemini 4 Carbon (Oct 2026)
    url: https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-4-carbon/
    kind: blog
  - title: Introducing Gemini 4 Hydrogen (Nov 2026)
    url: https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-4-hydrogen/
    kind: blog
  - title: Introducing Gemini 4 Neon (Nov 2026)
    url: https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-4-neon/
    kind: blog
  - title: Gemini 4 Live and Live Translate (Dec 2026)
    url: https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-live-gemini-4-live-translate/
    kind: blog
  - title: Gemini Titanium — Frontier Cyber Defense (Dec 2026)
    url: https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-titanium-frontier-cyber-defense/
    kind: blog
  - title: Introducing Gemini Helium (Dec 2026)
    url: https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-helium/
    kind: blog
  - title: "Genie 4: A New Generation of World Simulation (Oct 2026)"
    url: https://deepmind.google/blog/genie-4-a-new-generation-of-world-simulation/
    kind: blog
  - title: Introducing Genie 4 (Oct 2026)
    url: https://blog.google/innovation-and-ai/models-and-research/google-deepmind/introducing-genie-4/
    kind: blog
  - title: Veo 3.1 — Ingredients to Video (2026)
    url: https://blog.google/innovation-and-ai/technology/ai/veo-3-1-ingredients-to-video/
    kind: blog
  - title: Google Introduces New TPUs at Cloud Next '26 (TPU 8t & 8i, Apr 2026)
    url: https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/tpus-8t-8i-cloud-next/
    kind: blog
  - title: Eighth-Generation TPU Portfolio for the Agentic Era (Apr 2026)
    url: https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/eighth-generation-tpu-agentic-era/
    kind: blog
  - title: Introducing TPU 8tx and TPU 8i Max (Nov 2026)
    url: https://blog.google/innovation-and-ai/infrastructure-and-cloud/global-network/tpu-8i-max-and-8tx/
    kind: blog
  - title: "Benchmarking MoE Training on Ironwood Part 1: Scaling to 8K Chips (Nov 2026)"
    url: https://developers.googleblog.com/benchmarking-moe-training-on-ironwood-part-1-scaling-to-8k-chips/
    kind: blog
  - title: "Benchmarking MoE Training on Ironwood Part 2: Pursuing Peak Performance (Dec 2026)"
    url: https://developers.googleblog.com/benchmarking-moe-training-on-ironwood-part-2-pursuing-peak-performance/
    kind: blog
  - title: Announcing Long-Context Training on TPUs with MaxText Context Parallelism (Nov 2026)
    url: https://developers.googleblog.com/announcing-long-context-training-on-tpus-with-maxtext-context-parallelism/
    kind: blog
  - title: Optimizing Splash Attention with JAX and XLA on Ironwood TPU v7x (Dec 2026)
    url: https://developers.googleblog.com/optimizing-splash-attention-with-jax-and-xla-on-ironwood-tpu-v7x/
    kind: blog
  - title: Distributed LLM Training Across Metros — Streaming DiLoCo in MaxText (Nov 2026)
    url: https://developers.googleblog.com/distributed-llm-training-across-metros-streaming-diloco-in-maxtext/
    kind: blog
  - title: Systems Engineering Playbook — Optimizing Qwen 3.5 397B MoE on Ironwood TPU7x
    url: https://developers.googleblog.com/systems-engineering-playbook-optimizing-qwen-35-397b-moe-on-ironwood-tpu7x/
    kind: blog
  - title: Elastic Training Recovery with MaxText
    url: https://developers.googleblog.com/we-terminated-a-tpu-mid-training-and-it-recovered-in-seconds-introduction-to-elastic-training-with-maxtext/
    kind: blog
  - title: Continuous Checkpointing in Orbax and MaxText
    url: https://developers.googleblog.com/boost-training-goodput-how-continuous-checkpointing-optimizes-reliability-in-orbax-and-maxtext/
    kind: blog
  - title: Reproducing OLMo 3 7B Pre-Training in MaxText
    url: https://developers.googleblog.com/reproducing-olmo-3-7b-pre-training-in-maxtext-case-study-of-large-scale-training-on-tpus/
    kind: blog
  - title: MaxText Open-Source JAX/TPU Training Framework
    url: https://github.com/AI-Hypercomputer/maxtext
    kind: repository
  - title: Google Cloud TPU v5e Documentation
    url: https://cloud.google.com/tpu/docs/v5e
    kind: docs
  - title: Google Cloud TPU v5p Documentation
    url: https://cloud.google.com/tpu/docs/v5p
    kind: docs
  - title: Google Cloud TPU v6e (Trillium) Documentation
    url: https://cloud.google.com/tpu/docs/v6e
    kind: docs
  - title: Google Cloud TPU Ironwood (TPU7x) Documentation
    url: https://cloud.google.com/tpu/docs/tpu7x
    kind: docs
---

## Hardware Fleet & Interconnect Topology

Google DeepMind is the only major frontier lab operating end-to-end vertical co-design across custom ASICs (TPU), optical circuit-switched datacenter fabrics, compiler infrastructure (XLA/GSPMD/Pallas), distributed runtime (Pathways), and model architectures. In 2026, Google expanded to **four specialized 8th-generation TPU systems (`8t`, `8i`, `8tx`, `8i Max`)** in a single year.

| TPU Gen | Peak Compute / Chip or Pod | HBM / Chip or Pod | HBM BW / Chip | MXU / SRAM | ICI Interconnect | Max Pod Size | Topology | Evidence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **TPU v4** | 275 TFLOPs BF16 (~2.1× TPU v3 perf; 2.7× perf/W) | 32 GiB HBM2 | 1,200 GB/s | 128×128 (2 TensorCores × 4 MXUs + SparseCores) | Optical ICI + 3D-MEMS OCS (<5% cost, <3% power) | **4,096 chips** | Reconfigurable 3D Torus | T2/T3 |
| **TPU v5e** | **197 TFLOPs BF16** | **16 GiB** | **819 GB/s** | 128×128 (1 TensorCore, 4 MXUs, 0 SparseCores) | **400 GB/s** bidir ICI | **256 chips** | 2D Torus | T3 |
| **TPU v5p** | **459 TFLOPs BF16** | **95 GiB** usable (96 GiB physical) | **2,765 GB/s** | 128×128 (2 TensorCores × 4 MXUs; 16,384 MACs/cycle) | **1,200 GB/s** (4,800 Gbps/chip) | **8,960 chips** (6,144 max public Cloud job) | 3D Torus + OCS | T3 |
| **TPU v6e (Trillium)** | **918 TFLOPs BF16** | **32 GiB** (31.25 GiB usable) | **1,638 GB/s** | **256×256** (1 TensorCore × 2 MXUs; 65,536 MACs/cycle) | **800 GB/s** / chip | **256 chips** | 2D Torus | T3 |
| **TPU v7 (Ironwood)** | **4,614 TFLOPs FP8** / **2,307 TFLOPs BF16** (42.5 EF FP8/pod) | **192 GiB HBM3E** (1.69 PiB / ~1.90 PB decimal per pod) | **7,380 GB/s** | **256×256** + native **FP8** (2 TensorCores, 4 SparseCores) | **1,200 GB/s** bidir ICI + OCS + 100 Gbps DCN + host-bypass RDMA | **9,216 chips** | 3D Torus + OCS | T3 (silicon & MaxText benchmarks) / T4 (Gemini 3 mapping) |
| **TPU 8t** *(Apr 22, 2026)* | **121 ExaFlops FP4** / superpod (**up to 2.7×** prev-gen training perf) | **2 PB shared HBM** / superpod | Undisclosed (official blog) | Undisclosed (official blog) | **3D torus ICI** + **Virgo Network** DCN (flat 2-layer non-blocking, up to 4× DCN BW, 40% lower latency, >134K chips/fabric) | **9,600 chips** | 3D Torus + Virgo DCN + JAX/Pathways | T3 (`blog.google`) |
| **TPU 8i** *(Apr 22, 2026)* | **80% better** inference perf/\$ vs. prev gen | **288 GB HBM** / chip | Undisclosed | **384 MB on-chip SRAM** (3× prev gen) | **19.2 Tb/s ICI** | Undisclosed | **Boardfly** (>50% lower max network diameter) | T3 (`blog.google`) |
| **TPU 8tx & 8i Max** *(Nov 9, 2026)* | Specialized confidential (`8tx`) & highest-density massive-context (`8i Max`) systems | Undisclosed | Undisclosed | Undisclosed | Undisclosed | Undisclosed | 8th-gen portfolio expansion | T3 (`blog.google`) |

### Flagship Run-to-Pod Mapping
- **PaLM 540B (2022):** 6,144 TPU v4 chips across 2 × 3,072-chip pods (12-way TP + in-pod DP + host DP across pods).
- **Gemini 1.0 (2023):** Multiple TPU v4 and v5e pods across datacenters (exact total chip count undisclosed).
- **Gemini 1.5 (2024):** Multiple 4,096-chip TPU v4 pods across multiple datacenters.
- **Gemma 2 (2024):** Physical 3D torus shapes — 2B on 512 TPU v5e (2×16×16, multi-pod over 256-chip max pod); 9B on 4,096 TPU v4 (8×16×32); 27B on 6,144 TPU v5p (8×24×32).
- **Gemma 3 (2025):** Logical `(Data, Seq, Replica)` sharding axes — 1B on 512 TPU v5e (D=16, S=16, R=2; 2T tokens); 4B on 2,048 TPU v5e (D=16, S=16, R=8; 4T); 12B on 6,144 TPU v4 (D=16, S=16, R=24; 12T); 27B on 6,144 TPU v5p (D=24, S=8, R=32; 14T).
- **Gemini 2.5 (2025):** Multiple 8,960-chip TPU v5p pods across multiple datacenters (see [gemini-2-5.md](models/gemini-2-5.md)).
- **Gemma 4 (2026):** Logical `(Data, Seq, Replica)` sharding (`arXiv:2607.02770v2`, Table 2; see [gemma-4.md](models/gemma-4.md)) — E2B on **4,096 TPU v6e** `(16, 8, 32)`; E4B on **6,144 TPU v6e** `(16, 16, 24)`; 12B encoder-free on **12,288 TPU v4** `(16, 16, 48)`; 26B-A4B MoE on **6,144 TPU v6e** `(16, 16, 24)`; 31B on **10,240 TPU v6e** `(16, 16, 40)`.
- **Gemini 3 / 3.1–3.8 & Gemini 4 / Titanium / Helium (2025–2026):** Exact pod counts, chip assignments, and hardware mappings undisclosed.

### 2026 Model Lineup Additions
- **Gemini 3.1–3.8:** `Gemini 3.1 Pro` (`2026-02-19`), Flash-Lite / Live / TTS variants, and `Gemini 3.5–3.8` Flash / Live releases.
- **Open-weight releases:** **`Gemma 4`** (`2026-04-02`, Apache 2.0, `arXiv:2607.02770`, plus unified encoder-free **`Gemma 4 12B`** on `2026-06-03`) and **`DiffusionGemma`** (`2026-06-10`, 26B MoE block-diffusion LM, Apache 2.0, drafting 256-token paragraphs simultaneously for **up to 4× faster** local/low-concurrency text generation).
- **Gemini 4 & December 2026 models:** **`Gemini 4 Argon`** (`2026-10-13`, see multi-agent Minecraft evaluation `arXiv:2610.22319`), **`Carbon`** (`2026-10-28`), **`Hydrogen`** (`2026-11-12`), **`Neon`** (`2026-11-18`), **`Gemini 4 Live & Live Translate`** (Dec 2026), **`Gemini Titanium`** (`2026-12-16`, cyber defense), and **`Gemini Helium`** (`2026-12-18`, fast high-volume workloads).
- **World & video models:** **`Genie 4`** (`2026-10-27`, real-time interactive world simulation) and **`Veo 3.1`** (no official Veo 4 announced as of December 20, 2026).

### Fabric, Storage & Compiler Stack
- **3D-MEMS Optical Circuit Switches (OCS):** Both intra-pod TPU v4/v5p/v7 ICI and the inter-block **Jupiter Evolving** datacenter spine use 3D-MEMS optical mirrors instead of rigid electrical Clos spines, enabling fault-tolerant topology wraparound, live upgrades, **~40% lower networking power**, and **~30% lower capex**.
- **SparseCores:** Dedicated dataflow processors inside TPU v4/v7 accelerate sparse embedding lookups and MoE token routing alongside MXU TensorCores.
- **Pathways, GSPMD & MegaScale XLA:** Single-controller asynchronous dataflow orchestrator spanning multiple pods across datacenters; `GSPMD` shards single-device JAX programs; **MegaScale XLA** statically schedules collectives. Custom **Pallas** and **Tokamax Splash Attention** kernels recover utilization on block-sparse and MoE workloads after the 128×128 → 256×256 MXU shift. In `MaxText`, Google deprecated **AQT** in favor of **Qwix** for FP8/INT8 quantization.
- **Multi-Tier Checkpointing (Orbax / MTC):** Node-local ramdisk → in-cluster peer replication → durable GCS with **continuous checkpointing** and replica-parallel saving.

## Niche & Signature Pre-Training Techniques

- **2026 Ironwood (TPU v7x) MoE Batch-Split Scheduling (`DeepSeek-V3 671B`):** Google benchmarked DeepSeek-V3 671B entirely inside a single Ironwood ICI domain up to **8,192 chips**:
  - *Part 1 baseline (FSDP + EP):* `3,736 tok/s/chip` (**42.8% EMFU**) at 2,048 chips; `3,084` (**34.9%**) at 4,096; `2,501` (**28.9%**) at 8,192.
  - *Part 2 (**batch-split scheduling**, interleaving two half-sequence microbatches so TensorCore + both SparseCores stay busy, overlapping token and weight comms under compute + fused FP8 kernels):* **`4,997 tok/s/chip` (57% EMFU)** at 2,048 chips; **`4,790` (55% EMFU)** at 4,096; **`3,689` (45% EMFU)** at 8,192.
- **MaxText Long-Context Parallelism (`64K–14M` tokens, Nov 2026):** Implements All-Gather, A2A (Ulysses), P2P (Ring Attention), and hybrid USP atop **Tokamax Splash Attention**. **Llama 3.1 8B reaches 70% MFU at 4M tokens on TPU v5p**; P2P ring attention at **14M tokens** on 64 chips reaches **48.7% MFU on Ironwood (TPU v7x)** vs. **37.1%** on TPU v5p.
- **Gemma 3 → Gemma 4 Architectural Shift (`arXiv:2607.02770v2`):** Full dossier in [models/gemma-4.md](models/gemma-4.md). Key deltas: **`p`-RoPE (`p=0.25`)** on global layers (**-37.5% global KV cache**), **global `values = keys` reuse** (12B/26B-A4B/31B), **cross-layer KV cache sharing** (`20/35` E2B, `18/42` E4B), **encoder-free 12B** (35M RGB patch matmul + raw 40 ms audio chunk projection), **cross-attending autoregressive MTP drafter** with clustered `d×4,096` vocab head (E2B/E4B), and mobile / `Q4_0` / W8A8 vision QAT.
- **DiffusionGemma (`26B MoE`, Jun 2026):** Explores parallel block-diffusion text generation atop the Gemma 4 intelligence-per-parameter base — drafting entire 256-token paragraphs simultaneously with bidirectional attention for up to **4× faster** local / low-concurrency generation (Apache 2.0).
- **Slice-Granularity Elasticity & Split-Phase SDC Replay (`arXiv:2507.06261`):** Drops only faulted TPU slices in-flight (tens of seconds recovery, **~97% throughput**) and replays **~0.25%** of steps deterministically with per-device checksums (~**6%** confirmed real hardware corruption; **93.4%** productive TPU compute). Also open-sourced in MaxText elastic training.
- **Low-Communication WAN Pre-Training (DiLoCo Lineage):** Progresses from **DiLoCo** (`H=500`, 500× less communication) → **Streaming DiLoCo** (also shipped in **MaxText** for cross-metro LLM training, Nov 2026) → **Decoupled DiLoCo** (`arXiv:2604.21428`, Apr 2026, asynchronous quorum merging with adaptive grace windows).
- **AlphaFold 3 & Genie:** AlphaFold 3 pairs a 48-block Pairformer with EDM-style all-atom diffusion and AlphaFold-Multimer v2.3 cross-distillation; Genie 1–4 evolve unsupervised/interactive world models (Genie 4 adds next-gen real-time simulation).
- **Goodput Telemetry (`ml-goodput-measurement`):** Separates productive step compute (**Goodput**) from XLA compile, dataloader stalls, blocking checkpoints, and recovery (**Badput**).

## Operational Reliability & Cluster Lessons

- **PaLM 540B (2022):** ~20 loss spikes despite `z-loss`; recovered via ~100-step rollback and skipping 200–500 batches.
- **Chinchilla (2022):** Pure BF16 without FP32 master weights or stochastic rounding degraded validation loss.
- **Gemini 1.0 (2023):** SDC surfaced roughly every 1–2 weeks; redundant in-memory state copies lifted goodput from **85% → 97%**.
- **Gemini 2.5 (2025):** Hardware faults struck multiple times per hour across multi-8,960 TPU v5p pods; slice-granularity elasticity + SDC replay sustained **93.4%** net productive TPU compute.
- **2026 Open Systems Benchmarks:** Google Developers Blog documented **MaxText elastic recovery**, **Orbax continuous checkpointing**, **Splash Attention tuning via pure JAX/XLA on Ironwood**, **Qwen 3.5 397B MoE** optimization on Ironwood, and **OLMo 3 7B** reproduction in MaxText.

## Disclosure Boundaries

- **Primary verified (`T1`–`T3`):** TPU v4/v5e/v5p/v6e/v7 silicon docs & ISCA 2023; **TPU 8t, 8i, 8tx, and 8i Max** announcements on `blog.google` (Apr & Nov 2026); Pathways/GSPMD/MegaScale XLA; PaLM 1/2, Chinchilla, Gemma 1/2/3/**4** (`arXiv:2607.02770v2`), **DiffusionGemma**, AlphaFold 3, Genie 1; Gemini 1.0/2.5 reliability telemetry; DiLoCo / Streaming / Decoupled DiLoCo (`arXiv:2604.21428`); and 2026 Ironwood DeepSeek-V3 671B (`45–57% EMFU`), MaxText CP (`70% MFU @ 4M tok`), Splash Attention, and Orbax engineering posts.
- **Secondary / official announcement without full technical report (`T4`):** Analyst-reported per-chip specs/codenames for TPU 8t/8i (not present in official `blog.google` posts), Ironwood/TPU-8 production deployment mapping for Gemini 3 / Gemini 4, and architecture internals for Genie 2–4 and Veo 2–3.1.
- **Genuinely undisclosed:** Total chip counts, parameter/active-expert counts, pre-training token budgets, data mixtures, precision recipes, and post-mortems for **Gemini 1.5, 2.5, 3, 3.1–3.8, 4 (Argon/Carbon/Hydrogen/Neon), Titanium, and Helium**; official Cloud TPU technical docs for `8t`/`8i`/`8tx`/`8i Max` were not live as of December 20, 2026.
