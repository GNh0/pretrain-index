---
id: moe-fine-grained-comm-overlap-comet
name: "COMET & MegaScale-MoE: Fine-Grained MoE Comm-Compute Overlap & FP8 Comm Compression"
hardware_backends: [cuda-hopper-blackwell]
category: parallelism-communication
modalities:
  - text
  - multimodal
  - modality-agnostic
era: 2025
summary: "Eliminates MoE All-to-All communication stalls (often up to 47% of step time) via fine-grained shared-tensor dependency scheduling and fused comm-GEMM kernels (COMET / Flux), combined in MegaScale-MoE with per-sublayer parallelism, inter-/intra-operator overlap, and FP8 E4M3 communication compression (reducing BF16 collectives to FP8 All-to-All/AllGather with FP32 final reduction)."
optimizes:
  - systems-throughput
evidence_tier: T2_single_ablation
aliases:
  - COMET
  - Flux MoE
  - MegaScale-MoE
  - FP8 Communication Compression
scale_regimes:
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
edges:
  requires:
    - expert-parallelism-deepep
  synergizes_with:
    - 5d-parallelism-topology-mapping
    - fp8-blockwise-training
    - latent-moe-projected-experts
    - async-tp-gemm-comm-overlap
  conflicts_with: []
  evolved_from:
    - async-tp-gemm-comm-overlap
observations:
  - source_label: "COMET: Fine-Grained Computation-Communication Overlapping for MoE (ByteDance, arXiv:2502.19811)"
    date: "2025-02"
    scale:
      params_total: "Production MoE models deployed across 10,000-GPU-scale clusters"
      precision: "bf16/fp8"
    outcome: positive
    metric: "layer_and_e2e_speedup"
    delta: "1.96x single MoE layer speedup and 1.71x end-to-end speedup (targeting MoE communication taking up to 47% of step time)"
    notes: "Uses shared-tensor data-dependency analysis, task rescheduling, and adaptive workload assignment inside open-source bytedance/flux kernels."
    source_url: "https://arxiv.org/abs/2502.19811"
    locator: "Abstract & Evaluation"
  - source_label: "MegaScale-MoE (ByteDance Seed, arXiv:2505.11432)"
    date: "2025-10"
    scale:
      params_total: "352B MoE"
      precision: "bf16/fp8_comm"
    outcome: positive
    metric: "training_throughput_and_mfu"
    delta: "1.41M tokens/s (1.88x vs Megatron-LM) on 1,440 NVIDIA Hopper GPUs; MFU 32.48% (dropping to 27.89% under strong scaling, which reduced the number of micro-batches per pipeline and enlarged pipeline bubbles)"
    notes: "Combines customized per-sublayer parallelism (Attention vs FFN), inter-/intra-operator comm-compute overlap, and FP8 E4M3 comm compression (FP8 all-to-all + FP32 final reduction, FP8 all-gather for backward grads)."
    source_url: "https://arxiv.org/abs/2505.11432"
    locator: "Abstract & Evaluation (v3 Oct 2025)"
assumptions:
  relies_on:
    - "High-bandwidth NVLink intra-node + RDMA inter-node domains capable of overlapping DMA/P2P transfers alongside Tensor Core GEMMs"
    - "Dynamic scaling / FP32 accumulation on final reductions when compressing All-to-All / AllGather payloads to FP8 E4M3"
  why_it_stalled: "Coarse layer-level overlapping leaves GPU Tensor Cores idle waiting for complete MoE All-to-All dispatches and combines because the entire token batch must arrive before starting the grouped expert GEMM; BF16/FP32 collectives further saturate inter-node NIC bandwidth."
sources:
  - title: "COMET: Fine-Grained Computation-Communication Overlapping for Mixture-of-Experts"
    url: "https://arxiv.org/abs/2502.19811"
    kind: paper
  - title: "ByteDance Flux (COMET kernels repository)"
    url: "https://github.com/bytedance/flux"
    kind: repository
  - title: "MegaScale-MoE: Large-Scale Communication-Efficient Training of Mixture-of-Experts Models in Production"
    url: "https://arxiv.org/abs/2505.11432"
    kind: paper
---

## Mechanism

In large sparse MoE training, expert-parallel `All-to-All` dispatch and combine collectives frequently consume **up to 47%** of step time. **COMET** and **MegaScale-MoE** attack this bottleneck along three axes:

1. **Fine-Grained Shared-Tensor Dependency Decomposition (COMET / `bytedance/flux`):**
   - Breaks the monolithic `All-to-All → GroupedGEMM → All-to-All` pipeline along the **token/shared-tensor dimension** into fine-grained micro-chunks.
   - As soon as a peer shard's tokens arrive via P2P/NVLink write, the local **adaptive scheduler** immediately launches its expert GEMM tile on idle Tensor Cores while the remaining peer tokens are still in flight (likewise starting combine transfers as each output tile finishes).
2. **Per-Sublayer Parallelism & Inter-/Intra-Operator Overlap (MegaScale-MoE):**
   - Assigns different parallelism degrees to **Attention** vs **MoE FFN** sub-layers (since Attention scales with heads/sequence length while MoE scales with expert weights/tokens).
   - Overlaps both **intra-operator** (chunked GEMM + All-to-All) and **inter-operator** (e.g., attention backward / router / shared-expert compute vs routed-expert dispatch/combine).
3. **FP8 `E4M3` Communication Compression (MegaScale-MoE):**
   - Replaces bandwidth-heavy **BF16 TP `ReduceScatter`** with **FP8 `E4M3` `All-to-All`** followed by a local **FP32 final reduction** (preserving summation accuracy across ranks while halving wire bytes!).
   - Uses **FP8 `E4M3` `AllGather`** for backward gradients across tensor/expert parallel boundaries.

## Minimal Clean-Room Pseudocode

```python
import torch

def fp8_quant_with_scale(x: torch.Tensor, eps: float = 1e-12):
    # Per-tensor or blockwise dynamic scale for FP8 E4M3 wire compression (max = 448.0)
    amax = x.abs().amax().clamp(min=eps).float()
    scale = amax / 448.0
    q = (x.float() / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale

def overlap_moe_dispatch_and_gemm(chunks_q, chunks_scale, expert_w, world_size):
    """
    Conceptual COMET-style pipelined chunk loop + MegaScale-MoE FP8-to-FP32 combine.
    In production (bytedance/flux), NVLink DMA & Triton/CUTLASS tiles overlap inside
    a single persistent kernel with per-tile arrival barriers.
    """
    accum_fp32 = None
    for rank_chunk in range(world_size):
        # 1. Start async receive of (rank_chunk + 1) while computing rank_chunk
        x_fp32 = chunks_q[rank_chunk].float() * chunks_scale[rank_chunk]
        y_fp32 = torch.matmul(x_fp32.to(expert_w.dtype), expert_w).float()
        # 2. Accumulate partial expert / TP outputs strictly in FP32
        accum_fp32 = y_fp32 if accum_fp32 is None else accum_fp32 + y_fp32
    return accum_fp32
```

## Hyperparameter Knobs & Safe Defaults

- **Chunk granularity:** Start with `num_chunks = EP_degree` or `2 * EP_degree` inside an NVLink node; overly tiny chunks increase synchronization barriers and hurt GEMM tile occupancy.
- **FP8 comm accumulation:** Always perform the post-collective **final reduction in FP32** (never FP8 or BF16), and guard `amax` against zero-token chunks (`clamp(min=1e-12)`).
- **SM partitioning:** Tune communication vs compute SM split so async copy / P2P waits do not starve Tensor Core waves; on Hopper, pair with `WGMMA` persistent kernels inside `bytedance/flux`.
- **Micro-batches per pipeline (strong scaling):** Keep the number of micro-batches per pipeline sufficiently large — MegaScale-MoE reports MFU dropping from `32.48% → 27.89%` under **strong scaling** (increasing GPU count at fixed global batch size), which reduced micro-batches per pipeline and enlarged pipeline bubbles.

## 100-Step Smoke Test

- Verify FP8-compressed `All-to-All` + FP32 reduction vs exact BF16 `ReduceScatter` on a 100-step 1B–3B MoE proxy run: validation loss curve must track within `< 0.005` nats with zero NaNs/Infs and bounded gradient norm ratios (`0.95–1.05×`).
- Check Nsight Systems timeline for the MoE layer: confirm `All-to-All` communication bars overlap with expert GEMM bars rather than sitting strictly back-to-back.
- Test skewed routing (e.g., 10× more tokens routed to expert 0 than expert 7) to verify the adaptive workload scheduler does not deadlock or underflow `amax`.

## Tradeoffs, Failure Modes & Scale Behavior

- **FP8 outlier sensitivity:** Extreme activation spikes (common in early steps or layers lacking `qk-norm` / `z-loss`) can saturate per-tensor FP8 `E4M3` scaling during communication; use blockwise scaling or keep sensitive boundary layers in BF16.
- **Strong-scaling / low micro-batch-count regime:** Increasing GPU count at a fixed global batch size (or shrinking micro-batch count per pipeline) enlarges pipeline bubbles and cuts overlap efficiency (explicitly measured in MegaScale-MoE: `32.48% → 27.89%`).
- **Kernel portability:** COMET/Flux relies on tuned CUDA/CUTLASS/NVLink primitives — non-NVIDIA accelerators (TPU, Trainium, Ascend) require equivalent platform-native overlapped collectives (`MegaScale XLA` / `Pallas` / `NKI`).
