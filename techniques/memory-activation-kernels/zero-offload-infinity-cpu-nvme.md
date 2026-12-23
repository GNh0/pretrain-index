---
id: zero-offload-infinity-cpu-nvme
name: "Heterogeneous CPU/NVMe Offloading (ZeRO-Offload, ZeRO-Infinity & Double-Buffered Activation Offload)"
hardware_backends: [cuda-ampere-ada]
category: memory-activation-kernels
modalities:
  - modality-agnostic
era: 2021
summary: "Extends effective training memory past GPU HBM by offloading FP32 optimizer states and Adam updates to host CPU DRAM (ZeRO-Offload) or NVMe SSDs (ZeRO-Infinity), and by streaming saved layer activations to pinned host RAM with double-buffered async H2D prefetching during backward."
optimizes:
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - ZeRO-Offload
  - ZeRO-Infinity
  - Activation CPU Offloading
  - Double-Buffered Offload
  - DeepSpeed Offload
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: regime-dependent
trades_off:
  - systems-throughput
blast_radius: optimizer-loop
symptoms_addressed:
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - zero-fsdp-sharding
    - selective-activation-checkpointing
    - fused-transformer-block-kernels-liger
  conflicts_with:
    - cuda-graphs-and-expandable-segments
  evolved_from:
    - zero-fsdp-sharding
observations:
  - source_label: "ZeRO-Offload (Ren et al., Microsoft, USENIX ATC 2021)"
    date: "2021-01"
    scale:
      params_total: "Up to 13B on 1×V100 / 70B+ multi-GPU"
      precision: "fp16/fp32"
    outcome: positive
    metric: "single_gpu_model_size_capacity"
    delta: "Offloaded optimizer state and Adam update computation to CPU DRAM/SIMD cores, fitting ~10× larger models on limited GPU HBM with low overhead when GPU compute dominates PCIe transfer"
    notes: "Effective specifically when batch size and sequence length are large enough to amortize the per-step PCIe parameter/gradient transfer."
    source_url: "https://arxiv.org/abs/2101.06840"
    locator: "Section 3-5, Table 1-3"
  - source_label: "ZeRO-Infinity (Rajbhandari et al., Microsoft, SC 2021)"
    date: "2021-04"
    scale:
      params_total: "Up to 1T+ parameters on modest GPU clusters"
      precision: "fp16/fp32"
    outcome: positive
    metric: "max_trainable_model_scale"
    delta: "Extended offloading from CPU DRAM to NVMe SSD arrays via asynchronous bandwidth-centric I/O engines, breaking the host-RAM wall for extreme-scale models"
    notes: "Throughput becomes bounded by aggregate PCIe + NVMe read/write bandwidth rather than HBM capacity."
    source_url: "https://arxiv.org/abs/2104.07857"
    locator: "Section 3-5, Evaluation"
  - source_label: "Megatron-LM / Megatron-Core Activation CPU Offloading"
    date: "2024-06"
    scale:
      params_total: "Large & long-context production LLM runs"
      precision: "bf16/fp8"
    outcome: positive
    metric: "activation_hbm_savings"
    delta: "Double-buffered async D2H/H2D activation offloading frees substantial HBM without paying the ~33% extra recomputation FLOPs of full activation checkpointing when layer compute overlaps PCIe transfers"
    notes: "Incompatible with layer-level CUDA Graph capture due to dynamic host staging pointers/streams."
    source_url: "https://github.com/NVIDIA/Megatron-LM"
    locator: "megatron/core/transformer/transformer_block.py (cpu_offloading)"
assumptions:
  relies_on:
    - "High-bandwidth PCIe Gen4/Gen5 (32-64 GB/s unidirectional) or NVLink-C2C (Grace Hopper/Blackwell 450+ GB/s coherent interconnect)"
    - "Large enough per-step compute (large micro-batch or long sequence) to hide D2H/H2D PCIe transfers"
    - "Sufficient pinned host DRAM (and AVX-512/SIMD cores for CPU Adam) or NVMe RAID array bandwidth"
  why_it_stalled: "On standard PCIe-attached GPUs at small micro-batch sizes, PCIe transfer time exceeds GPU compute time and stalls MFU sharply; newer unified/coherent C2C hosts (GH200/GB200) are reviving offloading because host-device bandwidth jumps ~10×."
sources:
  - title: "ZeRO-Offload: Democratizing Billion-Scale Model Training"
    url: "https://arxiv.org/abs/2101.06840"
    kind: paper
  - title: "ZeRO-Infinity: Breaking the GPU Memory Wall for Extreme Scale Deep Learning"
    url: "https://arxiv.org/abs/2104.07857"
    kind: paper
  - title: "NVIDIA Megatron-LM Repository"
    url: "https://github.com/NVIDIA/Megatron-LM"
    kind: repository
---

## Problem & Motivation

Every parameter in standard mixed-precision AdamW consumes **16 bytes** (2B BF16 weights + 2B BF16 grads + 4B FP32 master weights + 4B `m` + 4B `v`), and long-context activations quickly consume hundreds of gigabytes more. When GPU HBM runs out and you cannot add more GPUs, you face two choices:
1. Recompute activations (`selective-activation-checkpointing`, costing up to +33% extra FLOPs).
2. **Spill cold tensors down the memory hierarchy** into abundant **CPU DRAM (terabytes/node)** or **NVMe SSDs (tens of terabytes/node)**.

## Mechanism & Clean-Room Architecture

Three offloading tiers exist, often mixed selectively:

1. **Optimizer-State Offload (ZeRO-Offload):** Keep forward/backward weights and activations on GPU HBM. After backward finishes, stream reduced BF16 gradients (`D2H`) over PCIe to pinned host DRAM, run **SIMD-vectorized CPU AdamW** (AVX-512 / OpenMP) against FP32 `master_weights, m, v` residing purely in CPU RAM, and stream updated BF16 weights back (`H2D`) before the next step. (Only runs **once per global optimizer step**, so large `grad_accum_steps` amortizes PCIe cost completely!)
2. **NVMe Offload (ZeRO-Infinity):** Adds a deep asynchronous `io_uring` / `libaio` staging pipeline below CPU RAM to stream parameter/optimizer partitions across multiple NVMe SSDs in parallel when even host DRAM is exhausted.
3. **Double-Buffered Layer Activation Offloading (Megatron-Core):** During forward, immediately copy saved activations of layer `l` to pinned CPU RAM on a dedicated `d2h_stream` while GPU computes layer `l+1`. During backward, prefetch layer `l-1`'s saved activations from CPU RAM into one of **two alternating GPU staging buffers** (`buf[l % 2]`) on `h2d_stream` while computing backward of layer `l`—zero recomputation FLOPs and near-zero stall *if* `t_layer_compute >= t_act_transfer`!

```python
class DoubleBufferedActOffload:
    """Conceptual double-buffered async CPU activation offload/prefetch for Transformer layers."""
    def __init__(self, num_layers: int, sample_shape: tuple[int, ...], dtype=torch.bfloat16):
        self.d2h_stream = torch.cuda.Stream()
        self.h2d_stream = torch.cuda.Stream()
        # Pre-allocated pinned host slots (avoid per-step pin_memory allocation stalls/leaks)
        self.cpu_slots = [torch.empty(sample_shape, dtype=dtype, pin_memory=True) for _ in range(num_layers)]
        # True two-slot alternating GPU prefetch ring buffer (slot = layer_idx % 2)
        self.gpu_buffers = [
            torch.empty(sample_shape, dtype=dtype, device="cuda"),
            torch.empty(sample_shape, dtype=dtype, device="cuda"),
        ]

    def offload_async(self, layer_idx: int, act: torch.Tensor):
        cur = torch.cuda.current_stream()
        self.d2h_stream.wait_stream(cur)
        with torch.cuda.stream(self.d2h_stream):
            self.cpu_slots[layer_idx].copy_(act, non_blocking=True)
            # Keep tensor alive until copy finishes before PyTorch reuses act storage
            act.record_stream(self.d2h_stream)

    def prefetch_async(self, layer_idx: int):
        if layer_idx < 0:
            return
        with torch.cuda.stream(self.h2d_stream):
            # Alternate between the two pre-allocated GPU buffers so prefetch overlaps compute
            self.gpu_buffers[layer_idx % 2].copy_(self.cpu_slots[layer_idx], non_blocking=True)

    def get_prefetched(self, layer_idx: int) -> torch.Tensor:
        torch.cuda.current_stream().wait_stream(self.h2d_stream)
        return self.gpu_buffers[layer_idx % 2]
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **PCIe Saturation & NUMA Locality:** Multi-socket servers split GPUs across NUMA nodes. If GPU 0 transfers to pinned RAM allocated on CPU Socket 1, traffic crosses the slow QPI/UPI/xGMI link and cuts effective bandwidth in half! Always pin training ranks to their local NUMA node (`numactl` / `OMP_PROC_BIND`).
- **Pinned Memory Exhaustion (`OOM-killer`):** `pin_memory=True` allocates **non-swappable** kernel pages. Over-allocating pinned staging buffers silently crashes the host OS or causes silent `cudaErrorMemoryAllocation` errors. Pre-allocate a fixed ring pool of pinned buffers instead of allocating per step!
- **Forgotten `grad_accum_steps` Scaling:** ZeRO-Offload looks 5× slower with `grad_accum_steps = 1` (paying full PCIe optimizer round-trip every micro-batch) and near-free with `grad_accum_steps = 16–32`.
- **Hard CUDA Graph Conflict:** Dynamic host-pinned copy streams and mutable per-layer staging pointers cannot live inside static CUDA Graph capture (`cuda-graphs-and-expandable-segments`).
- **Slow CPU Adam Threads:** Unoptimized PyTorch `torch.optim.AdamW` on CPU is ~10× slower than fused C++ AVX-512 `CPUAdam`; always ensure OpenMP threads match physical cores (not hyperthreads) across ranks on the same host (avoid oversubscribing `N_gpus * N_cores`).

## Knobs & Hyperparameters

| Knob | Typical Range | Effect & Tuning Rule |
|---|---|---|
| `offload_target` | `optimizer` (best ROI) / `activations` / `params` (NVMe) | Start with optimizer-only offload + large `grad_accum_steps` before touching params or activations. |
| `cpu_offloading_num_layers` | `20% – 80%` of layers | Offload only enough layers to fit HBM (keep hottest/outer layers resident on GPU!). |
| `cpu_offloading_double_buffering` | `True` | Required to overlap H2D prefetch with backward layer compute. |
| `cpu_adam_threads_per_rank` | `physical_cores / gpus_per_node` | Prevent OpenMP thread thrashing across 8 ranks sharing 1 host CPU. |
| `nvme_buffer_size` (ZeRO-Infinity) | `1 – 4 GB` per shard | Size to saturate NVMe queue depth without exhausting pinned RAM. |

## 100-Step Smoke Test

1. Verify exact numerical parity (`loss` and `grad_norm` over 10 steps) between GPU-only AdamW and CPU-offloaded AdamW on a toy model (catches missing `record_stream` race conditions immediately!).
2. Measure `t_step_gpu_only` vs `t_step_offload` with `grad_accum_steps=1` and `grad_accum_steps=8`, and inspect `torch.profiler` to confirm `D2H`/`H2D` streams overlap with compute rather than forming serial gaps.
3. Monitor host free RAM (`free -h` / `/proc/meminfo` `MemAvailable`) across 50 steps to ensure zero pinned-buffer leak.

## When NOT to Use

- Do **not** enable offloading when the model + optimizer + selective checkpointing already fits in GPU HBM—keeping hot state on HBM is always simpler and faster.
- Avoid NVMe offloading (`ZeRO-Infinity`) for high-MFU production pre-training clusters where adding nodes is cheaper than running at 5%–15% MFU bound by SSD bandwidth.
- Do **not** combine layer-level activation CPU offloading with `CUDA Graphs`.
