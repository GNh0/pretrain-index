---
id: fused-transformer-block-kernels-liger
name: "Fused Non-CE Transformer Block Kernels & Fine-Grained FP8 GEMMs (Liger Kernel & DeepGEMM)"
hardware_backends: [cuda-ampere-ada, cuda-hopper-blackwell]
category: memory-activation-kernels
modalities:
  - modality-agnostic
era: 2024
summary: "Eliminates HBM round-trips and intermediate activation copies for memory-bound Transformer block ops via fused Triton kernels for RMSNorm, RoPE, SwiGLU/GEGLU, and in-place backward passes (Liger Kernel), paired on Hopper with JIT-compiled fine-grained block-scaled FP8 dense and MoE grouped GEMMs (DeepGEMM)."
optimizes:
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - Liger Kernel
  - DeepGEMM
  - Fused RMSNorm
  - Fused RoPE
  - Fused SwiGLU
  - Block-Scaled FP8 Grouped GEMM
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
    - fused-chunked-cross-entropy
    - fp8-blockwise-training
    - flash-attention-training-backward
    - flex-attention-and-regional-compile
    - expert-parallelism-deepep
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Liger Kernel (Hsu et al., LinkedIn, 2024)"
    date: "2024-10"
    scale:
      params_total: "Llama / Qwen / Gemma / Mistral training suites"
      precision: "bf16/fp32"
    outcome: positive
    metric: "throughput_and_peak_memory"
    delta: "Fused Triton kernels (RMSNorm, RoPE, SwiGLU/GEGLU, plus CE) improved multi-GPU training throughput by ~20% and slashed peak GPU memory footprint dramatically across standard HuggingFace architectures"
    notes: "Note: fused chunked cross-entropy (covered separately in fused-chunked-cross-entropy) accounts for the largest memory cut on huge-vocab models, while block fusions eliminate the remaining elementwise HBM traffic."
    source_url: "https://arxiv.org/abs/2410.10989"
    locator: "Section 3-4, Table 1-2"
  - source_label: "DeepSeek DeepGEMM (2025)"
    date: "2025-02"
    scale:
      params_total: "DeepSeek-V3 / R1 Hopper sm_90a FP8 dense & MoE grouped GEMMs"
      precision: "fp8_e4m3fn + fp32 block scales"
    outcome: positive
    metric: "fp8_gemm_tflops_and_simplicity"
    delta: "Lightweight JIT-compiled CUDA kernels with fine-grained 1×128 / 128×128 scaling achieved high Hopper Tensor Core utilization on both dense and MoE grouped GEMMs in ~300 lines of core kernel logic"
    notes: "Bypasses cuBLASLt scaling-layout restrictions and slow ahead-of-time CUTLASS template compilation."
    source_url: "https://github.com/deepseek-ai/DeepGEMM"
    locator: "README & benchmarks"
assumptions:
  relies_on:
    - "Triton runtime (Liger) or Hopper sm_90a CUDA 12.3+ / CUTLASS primitives (DeepGEMM)"
    - "Standard block topologies (RMSNorm, RoPE, SwiGLU/GEGLU, grouped MoE GEMMs)"
    - "Strict dtype fidelity inside reduction accumulators (FP32 internal RMS/RoPE math)"
  why_it_stalled: "Fused non-CE kernels often save modest HBM compared to fused CE alone, Triton autotuning introduces warmup stalls on dynamic shapes, and DeepGEMM's block-scaled TMA/WGMMA layouts are tightly coupled to Hopper/Blackwell FP8 Tensor Cores."
sources:
  - title: "Liger Kernel: Efficient Triton Kernels for LLM Training"
    url: "https://arxiv.org/abs/2410.10989"
    kind: paper
  - title: "DeepSeek DeepGEMM: Clean and Efficient FP8 GEMM Kernels with Fine-Grained Scaling"
    url: "https://github.com/deepseek-ai/DeepGEMM"
    kind: repository
---

## Problem & Motivation

Linear projections and FlashAttention account for ~90%+ of *FLOPs* in a Transformer, yet un-fused elementwise operations—`RMSNorm`, `RoPE` (trig sin/cos + slicing + concatenation), `SwiGLU` (`silu(gate) * up`), and residual adds—often consume **30%–50% of wall-clock time and huge activation HBM** because eager PyTorch launches dozens of small kernels, writing `[B, S, d]` or `[B, S, 4d]` intermediates to HBM and reading them right back!

*(Note: this entry focuses on **non-CE Transformer block fusions & fine-grained FP8 GEMMs**; vocabulary-scale cross-entropy fusion is covered separately in `fused-chunked-cross-entropy`.)*

## Mechanism & Clean-Room Architecture

1. **Liger Block Fusions (Triton, Memory-Bound Ops):**
   - **Fused RMSNorm:** Computes `r = rsqrt(mean(x^2) + eps)` in FP32 inside registers, applies `x * r * w`, and caches only the tiny `[B*S]` vector `r` for backward (not intermediate squared/normalized tensors!).
   - **Fused RoPE:** Applies `cos/sin` rotations to both `Q` and `K` in-place in a single kernel launch—eliminating 6–8 eager slice/cat/mul allocations per layer.
   - **Fused SwiGLU / GEGLU (with In-Place Backward):** Computes `silu(a) * b` in one pass; during backward, **overwrites `a` and `b` saved buffers in-place** with `dL/da` and `dL/db`—halving MLP activation peak memory during backward!
2. **DeepGEMM (Hopper `sm_90a`, Compute-Bound FP8):**
   - Standard `cuBLAS` FP8 GEMMs only support coarse per-tensor/per-row scaling, which breaks down on heavy-tailed LLM/MoE activations.
   - **DeepGEMM** JIT-compiles minimal CUDA kernels performing **two-level accumulation** directly inside `WGMMA`: run fast FP8 `E4M3` MMA across tiles of `K=128`, then promote partial accumulators to FP32 registers and multiply by fine-grained `1×128` (activation) × `128×128` (weight) scales *before* adding into the output accumulator! Supports both **contiguous** and **masked grouped GEMMs** for MoE experts without zero-padding waste.

```python
import triton
import triton.language as tl

@triton.jit
def fused_swiglu_fwd_kernel(a_ptr, b_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    """Single-pass fused SwiGLU: out = silu(a) * b with zero intermediate HBM writes."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements

    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    sig_a = tl.sigmoid(a)
    out = (a * sig_a) * b
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)
```

*(In backward, recompute `sig_a` in registers from saved `a, b` and write `da = db_out * b * sig_a * (1 + a * (1 - sig_a))` and `db = db_out * a * sig_a` directly back into `a_ptr`/`b_ptr` to avoid allocating two extra `[B, S, d_ff]` tensors!)*

## Practitioner Gotchas & Code-vs-Paper Divergences

- **In-Place Backward Aliasing Trap:** Liger's in-place SwiGLU backward mutates saved `a, b` tensors. If a custom residual branch, activation logger, or autograd hook still holds a reference to `a` or `b` after forward, you get **silent gradient corruption** or `RuntimeError: modified by inplace operation`.
- **FP32 Cast Regressions Inside Triton:** Early custom RMSNorm/RoPE kernels computed `mean(x^2)` or `cos/sin` rotation in BF16 instead of FP32—causing subtle late-stage long-context drift (`>8K` tokens). Always cast accumulators to `tl.float32` internally.
- **Double-Fusion Conflict with `torch.compile`:** Wrapping Liger custom Triton autograd ops inside `torch.compile` works well if registered cleanly, *but* can inhibit further horizontal fusion across `residual_add + rmsnorm`. Always benchmark `eager + Liger` vs `regional torch.compile` vs `both` on your exact model!
- **Triton Autotune Stalls on Variable Shapes:** If micro-batch sequence lengths vary dynamically step-to-step, Triton re-runs autotuning sweeps constantly. Pad/bucket shapes or disable dynamic shapes.
- **DeepGEMM Alignment & Scale Layout:** DeepGEMM demands strict alignment (multiples of 128 along `K`/`N` for block scales) and Hopper `sm_90a` specifically (not generic `sm_90` or `sm_80`); missing the `a` architecture flag fails at JIT compile time.

## Knobs & Hyperparameters

| Knob | Typical Range | Effect & Tuning Rule |
|---|---|---|
| `use_liger_rmsnorm` | `True` (with FP32 internal math) | Always profitable; also supports Gemma zero-centered `(1 + w)` offset flag (`in_place`/`offset`). |
| `use_liger_rope` | `True` | Eliminates ~6–8 small ops/layer; ensure `position_ids` match BF16/FP32 reference. |
| `use_liger_swiglu` | `True` (when not sharing inputs) | Saves large MLP intermediate buffers; disable if debugging autograd retention hooks. |
| `fp8_block_shape` (DeepGEMM) | `1×128` act / `128×128` weight | Matches `fp8-blockwise-training` recipe cleanly with minimal scaling overhead. |
| `gemm_layout` (MoE) | `contiguous_grouped` / `masked_grouped` | Use contiguous grouped for training dispatch and masked grouped for CUDA-graph-friendly decode/dispatch. |

## 100-Step Smoke Test

1. Unit-test every fused kernel forward **and** backward (`dL/dx`, `dL/dw`) against eager FP32-promoted PyTorch reference across odd hidden dims, `BF16`, and extreme inputs (`±20`); confirm `max_abs_diff < 1e-2` BF16 / `< 1e-4` FP32.
2. Benchmark full layer step time and peak `torch.cuda.max_memory_allocated()` comparing: (a) eager, (b) `torch.compile`, (c) Liger fusions, (d) Liger + `torch.compile`.
3. For DeepGEMM, verify `nvcc`/`sm_90a` JIT succeeds on step 1 and check FP8 vs BF16 cosine similarity (`> 0.999`) on a real linear layer.

## When NOT to Use

- Do **not** blindly force manual Liger kernels on top of `torch.compile` without benchmarking—Inductor sometimes generates equally fast fused `residual + rmsnorm` kernels when unblocked by opaque custom autograd functions.
- Do **not** use DeepGEMM on A100/L40S (`sm_80`/`sm_89`) or architectures lacking FP8 block-scale TMA/WGMMA support.
