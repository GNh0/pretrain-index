---
id: triton-tile-compiler-kernel-codesign
name: "Tile-Level Kernel Co-Design Compilers (OpenAI Triton & AWS Trainium NKI)"
hardware_backends: [cuda-ampere-ada, cuda-hopper-blackwell, tpu, amd-rocm, aws-trainium]
category: memory-activation-kernels
modalities:
  - modality-agnostic
era: 2019
summary: "Replaces thread/warp-level CUDA or raw hardware ISA programming with Python-embedded block/tile abstractions (Triton for GPUs; Neuron Kernel Interface / NKI for AWS Trainium NeuronCores). Compilers lower statically shaped tile operations directly into fused shared-memory / SBUF / PSUM DMA pipelines, unlocking custom FlashAttention, fused RMSNorm/RoPE/SwiGLU, and MoE kernels across heterogeneous accelerators."
optimizes:
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - OpenAI Triton
  - Neuron Kernel Interface
  - NKI
  - Tile-Level Compilers
  - Pallas-Style Tile Kernels
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - flash-attention-training-backward
    - fused-transformer-block-kernels-liger
    - fused-chunked-cross-entropy
    - flex-attention-and-regional-compile
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations (Tillet, Kung & Cox, MAPL 2019)"
    date: "2019-06"
    scale:
      params_total: "Foundational GPU matrix multiplication & convolution kernels"
      precision: "fp16/fp32"
    outcome: positive
    metric: "kernel_productivity_and_throughput"
    delta: "Matched or outperformed hand-tuned vendor libraries (cuBLAS/cuDNN) on tiled GEMM/blocked ops while abstracting away explicit warp/thread synchronization and shared-memory bank conflicts"
    notes: "Introduced the LLVM-based tile IR adopted widely in PyTorch Inductor, Liger, FlashAttention prototypes, and modded-nanogpt speedruns."
    source_url: "https://doi.org/10.1145/3315508.3329973"
    locator: "Abstract & Evaluation (ACM MAPL 2019, pp. 10-19)"
  - source_label: "AWS Neuron Kernel Interface (NKI) Samples & Trainium2 Hardware Stack"
    date: "2025-06"
    scale:
      params_total: "AWS Trainium1 / Trainium2 UltraServers (64 chips, 6 TB HBM, 83.2 PF dense / 332.8 PF sparse FP8)"
      precision: "bf16/fp8"
    outcome: positive
    metric: "non_nvidia_kernel_programmability"
    delta: "Adapted Triton/NumPy-style Python tile semantics directly onto NeuronCore bare-metal instructions with explicit SBUF/PSUM on-chip memory hierarchy and asynchronous DMA control"
    notes: "Enables fused FlashAttention, MoE, and custom norm/activation kernels on non-NVIDIA Trainium silicon without dropping to raw assembly."
    source_url: "https://github.com/aws-neuron/nki-samples"
    locator: "Repository README & reference kernels"
assumptions:
  relies_on:
    - "Explicit on-chip scratchpad memory (GPU SRAM / shared memory, Trainium SBUF/PSUM, TPU VMEM) where keeping fused intermediates avoids HBM round-trips"
    - "Statically shaped power-of-2 tile blocks matching hardware systolic array / Tensor Core tile dimensions (e.g., 128x128 on H100/TPU v5p, 256x256 on TPU v6e/v7)"
  why_it_stalled: "Hand-writing CUDA/PTX/SASS or custom ASIC assembly requires weeks of tuning per architecture generation, while eager framework ops materialize every intermediate tensor to slow HBM — leaving 2-4x memory-bandwidth-bound speedup on the table."
sources:
  - title: "Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations (MAPL 2019)"
    url: "https://doi.org/10.1145/3315508.3329973"
    kind: paper
  - title: "OpenAI Triton Repository"
    url: "https://github.com/triton-lang/triton"
    kind: repository
  - title: "AWS Neuron NKI Samples Repository"
    url: "https://github.com/aws-neuron/nki-samples"
    kind: repository
---

## Mechanism

Modern accelerators (GPUs, TPUs, AWS Trainium) are overwhelmingly **HBM-bandwidth-bound** on element-wise, reduction, normalization, and attention-mask ops. Running `RMSNorm → RoPE → Residual` or `SiLU(x) * y` as separate PyTorch/JAX ops reads and writes the full activation tensor to HBM repeatedly.

**Tile-level kernel compilers** (`Triton`, `AWS NKI`, and TPU's `Pallas`) expose a **middle abstraction** between high-level tensor graphs and raw SIMT/ASIC assembly:

1. **Block/Tile Programming Model:** Each program instance operates on a statically shaped 2D/1D **tile** (e.g., `[BLOCK_M, BLOCK_K]`) instead of individual scalar threads. The programmer specifies *what* tile math runs and *which* tiles are fused; the compiler synthesizes warp/thread mapping, coalesced loads, shared-memory layouts, bank-conflict swizzling, and software pipelining.
2. **GPU Path (OpenAI Triton):** Compiles `@triton.jit` Python functions through Triton-IR → Triton-GPU-IR → LLVM → PTX/cubin (and AMD ROCm HSACO), powering `torch.compile`, `fused-transformer-block-kernels-liger`, and `fused-chunked-cross-entropy`.
3. **Custom ASIC Path (AWS Trainium NKI):** Mirrors Triton/NumPy tile syntax inside `@nki.jit` while explicitly exposing **NeuronCore's memory hierarchy**: **`HBM`** (off-chip), **`SBUF`** (state buffer / on-chip SRAM scratchpad), and **`PSUM`** (partial-sum systolic accumulator buffer) plus asynchronous **DMA** engines and dedicated tensor/vector/scalar engines.

## Minimal Clean-Room Pseudocode

```python
# Conceptual Triton tile-level fused RMSNorm kernel (eliminates HBM round-trips)
import triton
import triton.language as tl

@triton.jit
def fused_rmsnorm_fwd(X_ptr, W_ptr, Y_ptr, stride_x, N, eps, BLOCK_N: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N

    # Load entire row tile once from HBM into on-chip registers/SRAM
    x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    # Reduce variance strictly in FP32 inside SRAM (zero HBM intermediates)
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    y = (x * rstd) * w

    tl.store(Y_ptr + row * stride_x + cols, y, mask=mask)
```

*(On AWS Trainium NKI, the same tile structure uses `nl.load(x_hbm)` → explicit `SBUF` tile math / `nl.matmul` accumulating into `PSUM` → `nl.store(y_hbm)` across NeuronCore partition/free axes.)*

## Hyperparameter Knobs & Safe Defaults

- **Tile shapes (`BLOCK_M, BLOCK_N, BLOCK_K`):** Choose powers of 2 matching the target silicon's native systolic array/Tensor Core geometry (e.g., `64/128` on H100/B200; `128` partition axis on Trainium; `128→256` on TPU v5p→v6e/v7).
- **`num_warps` & `num_stages` (Triton):** Start with `num_warps=4` or `8` and `num_stages=2..4` for matmul/attention pipelining; autotune via `@triton.autotune` across `(BLOCK_*, num_warps, num_stages)`.
- **Accumulation precision:** Always upcast reductions (`sum`, `rsqrt`, `softmax` LSE, GEMM accumulators) to **FP32** inside registers/PSUM before downcasting back to BF16/FP8 on store.
- **Masking boundary tiles:** Explicitly pass `mask=..., other=0.0` (or `-inf` for softmax) whenever hidden dimension `N` or sequence length `L` is not a multiple of `BLOCK_N`.

## 100-Step Smoke Test

- Verify **exact numerical parity** against an eager FP32 PyTorch/JAX reference across both aligned shapes (`N = 4096`) and unaligned tail shapes (`N = 4099`) for both forward outputs and backward input/weight gradients (`max_abs_diff < 1e-3` in BF16, `< 1e-5` in FP32).
- Check **register spilling** and **occupancy** (`ptxas` spill bytes == 0; achieved GB/s >= 75–85% of peak HBM bandwidth for memory-bound norm/activation kernels).
- Re-benchmark with `torch.compile` enabled so Python wrapper/launch overhead doesn't mask kernel savings.

## Tradeoffs, Failure Modes & Scale Behavior

- **First-step compilation latency:** Autotuning and JIT compiling dozens of tile shapes adds minutes at startup unless kernels are warmed up/cached persistently before launching large multi-node jobs.
- **Shared memory / SBUF overflow:** Choosing oversized `BLOCK_N` or `num_stages` silently spills registers to slow local memory on GPUs (or throws hard SBUF capacity errors on Trainium NKI) — slashing throughput 2–5×.
- **Tiny-kernel launch overhead vs fusion:** For tiny `< 500M` models or small batch sizes, fusing across *multiple* layers (or wrapping with CUDA Graphs / `flex-attention-and-regional-compile`) matters more than micro-optimizing a single tile.
- **Hardware generation drift:** Optimal tile sizes do **not** transfer unchanged across generations (e.g., A100 → H100 → Blackwell WGMMA/tcgen05, or TPU v5p `128×128` → v6e/v7 `256×256` MXU).
