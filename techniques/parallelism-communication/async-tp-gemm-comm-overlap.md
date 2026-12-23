---
id: async-tp-gemm-comm-overlap
name: "Async Tensor Parallelism & Fine-Grained GEMM-Communication Overlap (Flux / Domino / Triton-distributed)"
hardware_backends: [cuda-ampere-ada, cuda-hopper-blackwell]
category: parallelism-communication
modalities:
  - modality-agnostic
era: 2024
summary: "Breaks the serial stall between Megatron TP/SP collectives (All-Gather, Reduce-Scatter) and linear GEMMs by decomposing matrices into micro-tiles and fusing remote NVLink/symmetric-memory transfers directly into GEMM prologues/epilogues (Flux, Triton-distributed) or batch-sliced micro-chunks (Domino)."
optimizes:
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - Async TP
  - Flux
  - Domino
  - Triton-distributed
  - GEMM-Comm Overlap
  - Symmetric Memory TP
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
edges:
  requires:
    - tensor-sequence-parallelism
  synergizes_with:
    - 5d-parallelism-topology-mapping
    - fp8-blockwise-training
    - fused-transformer-block-kernels-liger
  conflicts_with:
    - batch-invariant-deterministic-kernels
  evolved_from:
    - tensor-sequence-parallelism
observations:
  - source_label: "FLUX (Chang et al., ByteDance, MLSys 2025 / arXiv 2024)"
    date: "2024-06"
    scale:
      params_total: "7B-70B dense LLMs (up to 128 GPUs)"
      precision: "bf16/fp16/fp8"
    outcome: positive
    metric: "tp_comm_overlap_and_speedup"
    delta: "Decomposed GEMM and collective ops into fine-grained tile-level fused kernels over NVLink/NVSHMEM, hiding the bulk of TP All-Gather and Reduce-Scatter latency behind Tensor Core compute"
    notes: "Reports significant end-to-end training and prefill speedups over Megatron-LM synchronous TP on H100/A100 clusters when TP stays within high-bandwidth NVLink domains."
    source_url: "https://arxiv.org/abs/2406.06858"
    locator: "Section 3-5, Table 1-3"
  - source_label: "Domino (Wang et al., Microsoft Research, 2024)"
    date: "2024-09"
    scale:
      params_total: "GPT-style LLMs on multi-GPU nodes"
      precision: "fp16/bf16"
    outcome: positive
    metric: "comm_overlap_efficiency"
    delta: "Eliminated blocking TP communication stalls via generic batch-independent tensor slicing without requiring custom monolithic fused CUDA GEMMs"
    notes: "Easier to maintain across architectures than fused CUTLASS kernels, though micro-chunking reduces per-GEMM arithmetic intensity slightly if chunks become too small."
    source_url: "https://arxiv.org/abs/2409.15241"
    locator: "Section 3-4, Evaluation"
  - source_label: "Triton-distributed (ByteDance Seed, 2025)"
    date: "2025-04"
    scale:
      params_total: "Multi-node NVLink/NVSHMEM distributed LLM workloads"
      precision: "bf16/fp8"
    outcome: positive
    metric: "programmability_and_overlap"
    delta: "Exposed OpenSHMEM/NVSHMEM symmetric-memory primitives directly in Triton, matching hand-tuned CUTLASS/FLUX overlap speedups with far fewer lines of kernel code"
    notes: "Supports compiler-driven fusion of remote tile fetches and scatter reductions on Hopper and Blackwell GPUs."
    source_url: "https://arxiv.org/abs/2504.19442"
    locator: "Section 3-5, Experiments"
assumptions:
  relies_on:
    - "High-bandwidth peer-to-peer intra-node interconnect (NVLink/NVSwitch) supporting CUDA symmetric memory or NVSHMEM"
    - "Sufficiently large token count per GEMM (M * S) so compute duration covers or exceeds remote tile transfer time"
    - "Static or bucketed tensor shapes for persistent buffer allocation and tile-scheduling heuristics"
  why_it_stalled: "Fused async TP kernels require tight coupling to hardware microarchitecture (sm_90/sm_100 TMA, WGMMA, NVSHMEM barriers) and can starve Tensor Cores when SM resources are poorly partitioned between communication copy engines and compute warps."
sources:
  - title: "FLUX: Fast Software-based Communication Overlap On GPUs Through Kernel Fusion"
    url: "https://arxiv.org/abs/2406.06858"
    kind: paper
  - title: "Domino: Eliminating Communication in LLM Training via Generic Tensor Slicing and Overlapping"
    url: "https://arxiv.org/abs/2409.15241"
    kind: paper
  - title: "Triton-distributed: Programming Overlapping Kernels on Distributed AI Systems with the Triton Compiler"
    url: "https://arxiv.org/abs/2504.19442"
    kind: paper
---

## Problem & Motivation

Standard Megatron Tensor Parallelism with Sequence Parallelism (`TP+SP`) executes **sequentially**: a rank waits for an `All-Gather` of input activations `X` across all `TP` GPUs to finish before starting the column-parallel GEMM, and waits for the row-parallel GEMM to finish before launching the `Reduce-Scatter` of outputs. Even over 900 GB/s NVLink 4.0, these serial communication bubbles consume 15%–35% of step time at `TP=8` or high-throughput FP8 GEMMs where compute shrinks faster than interconnect latency.

Overlap via separate CUDA streams (naive coarse-grained overlap) fights for GPU SM scheduling and still requires full-tensor synchronization boundaries before/after each layer. **Async TP** eliminates those barriers by slicing tensors into micro-tiles and overlapping transfer and math *within* the same kernel or micro-chunk pipeline.

## Mechanism & Clean-Room Architecture

Two complementary designs dominate 2024–2026 stacks:

1. **Kernel-Fused Symmetric-Memory Overlap (FLUX / Triton-distributed):**
   - **All-Gather + GEMM (Column-Parallel):** Allocate input buffers in CUDA/NVSHMEM symmetric memory visible across all `TP` peers. Split the GEMM along `M` (tokens) into `K_tiles = TP` (or finer) blocks. Rank `r` computes its *local* tile immediately while a background DMA/TMA/copy-engine stream pulls remote peer tiles `(r+1) % TP, ...` into a ring buffer, signaling arrival via lightweight per-tile flags (spin-wait barriers) so Tensor Cores consume each tile the instant it lands.
   - **GEMM + Reduce-Scatter (Row-Parallel):** Reverse the pattern. Swizzle tile execution order so each rank computes tiles destined for peer `p` first, writes partial tiles directly to peer `p`'s symmetric scratchpad (or reduces in-place via fused epilogue / atomic reduction), avoiding a separate global `Reduce-Scatter` kernel launch.
2. **Stream-Level Generic Slicing (Domino):** Split the input batch dimension into 2–4 micro-chunks and interleave `[Chunk 0 Comm] -> [Chunk 0 Compute || Chunk 1 Comm] -> ...` purely with framework ops + async NCCL streams, trading a tiny bit of GEMM efficiency for full portability.

```python
def async_ag_gemm_column_parallel(local_x, local_w, tp_group, symm_buf, flags):
    """Conceptual tile-level All-Gather + GEMM overlap (FLUX / Triton-distributed style)."""
    rank, world = tp_group.rank(), tp_group.size()
    m_local = local_x.size(0)
    out = torch.empty((world * m_local, local_w.size(0)), device=local_x.device, dtype=local_x.dtype)

    # Launch asynchronous peer-to-peer DMA copies in ring order (skipping local rank)
    for step in range(1, world):
        src = (rank + step) % world
        copy_stream_put_async(symm_buf[src], remote_ptr=(src, local_x), signal=flags[src])

    # 1. Compute local tile IMMEDIATELY with zero network wait
    out[rank * m_local : (rank + 1) * m_local] = local_x @ local_w.T

    # 2. Consume remote tiles in arrival order as copy signals flip
    for step in range(1, world):
        src = (rank + step) % world
        wait_signal_on_gpu(flags[src])  # device-side spin/acquire barrier, no host sync
        out[src * m_local : (src + 1) * m_local] = symm_buf[src] @ local_w.T

    reset_signals(flags)
    return out
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **SM Partitioning Collapse:** Naive async overlap steals SMs for copy kernels during peak GEMMs, hurting Tensor Core occupancy by 10%–20%. On Hopper/Blackwell, prefer hardware TMA/copy engines (`cudaMemcpyAsync` / `nvlink` CE) or tune `num_comm_sms` explicitly rather than burning 16+ SMs polling network queues.
- **FP8 Dynamic Scaling Complication:** In FP8 row-parallel GEMM + `Reduce-Scatter`, partial sums must either accumulate/transfer in **BF16/FP32** before final rounding, or carry synchronized block scales—quantizing partial sums prematurely before reduction amplifies rounding error across `TP=8` ranks.
- **Non-Determinism Risk:** Fused epilogue atomic reductions or peer-arrival-order accumulation can change floating-point summation order across steps; verify loss parity and disable async non-deterministic reductions when bisecting loss spikes (`batch-invariant-deterministic-kernels`).
- **NVSwitch / P2P Topology Requirement:** Running symmetric-memory TP across PCIe-only GPUs or inter-node InfiniBand without proper GPUDirect/NVSHMEM rail setup silently falls back to slow host-staged copies or hangs on barrier wait.
- **Variable Sequence Lengths & Dynamic Shapes:** Symmetric-memory ring buffers require pre-allocated worst-case capacities and exact shape alignment along `M % TP == 0`; dynamic unpadded shapes break tile indexing unless padded or routed through eager fallback.

## Knobs & Hyperparameters

| Knob | Typical Range | Effect & Tuning Rule |
|---|---|---|
| `tp_comm_overlap_splits` | `2 – 8` | Number of `M`-axis chunks/tiles. Too low leaves bubbles; too high shrinks tile arithmetic intensity. |
| `num_comm_sms` | `0 (CE) or 2 – 8` | Reserve minimal SMs for ring signaling; verify total GEMM TFLOPs stays >90% of isolated cuBLAS. |
| `use_symmetric_memory` | `True` (NVLink) | Enables direct P2P stores/loads via `torch.distributed._symmetric_memory` or NVSHMEM. |
| `partial_reduce_dtype` | `bf16` / `fp32` | Never run `Reduce-Scatter` summation in raw unscaled FP8. |
| `min_tokens_for_overlap` | `1024 – 4096` | Below this token count per micro-batch, kernel launch + barrier overhead outweighs overlap savings. |

## 100-Step Smoke Test

1. Benchmark one Transformer block (`qkv` + `proj` + `fc1` + `fc2`) at target `(B, S, d)` on `TP=8` with synchronous TP vs async TP. Confirm **both** reduced step time (`>= 10%` wall-clock win on `TP=8` H100/B200) and numerical parity (`max_abs_diff < 1e-2` BF16 / `< 1e-4` FP32 on forward & grads).
2. Run a 50-step check under `TORCH_USE_CUDA_DSA=1` or repeated barrier stress test to confirm zero stale-flag race conditions across consecutive micro-batches.
3. Verify zero hang when combining with `CUDA Graphs` (symmetric buffers must have static addresses across graph replays).

## When NOT to Use

- Do **not** deploy kernel-fused Async TP on single-GPU or `TP=1` / `TP=2` runs where FSDP2 communication already hides cleanly behind backward compute.
- Avoid custom FLUX/NVSHMEM kernels on hardware lacking NVLink symmetric-memory support (e.g., consumer PCIe cards or heterogeneous cloud instances)—use Domino-style stream slicing or lower `TP` instead.
- Do not enable if debugging subtle silent numerical corruption or requiring strict bitwise determinism unless using deterministic ordered reductions.
