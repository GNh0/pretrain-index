---
id: batch-invariant-deterministic-kernels
name: "Batch-Invariant & Deterministic GPU Kernels (Reproducible Training & Train-Infer Parity)"
hardware_backends: [cuda-ampere-ada]
category: fault-tolerance-ops
modalities:
  - modality-agnostic
era: 2025
summary: "Eliminates practical LLM GPU nondeterminism—shown by Thinking Machines Lab to arise chiefly from batch-size-dependent reduction orders (Split-K, Stream-K, dynamic Split-KV, variable-row RMSNorm) under floating-point non-associativity—by enforcing fixed tiling and reduction trees across RMSNorm, matmul, and attention (batch_invariant_ops)."
optimizes:
  - stability
evidence_tier: T1_replicated_ablation
aliases:
  - Batch-Invariant Kernels
  - batch_invariant_ops
  - Deterministic LLM Inference & Training
  - Train-Infer Bitwise Parity
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: distributed-kernel
symptoms_addressed:
  - loss-spike
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - silent-data-corruption-and-straggler-mitigation
    - stateful-dataloader-resumption-bugs
  conflicts_with:
    - async-tp-gemm-comm-overlap
  evolved_from: []
observations:
  - source_label: "Thinking Machines Lab — Defeating Nondeterminism in LLM Inference (2025)"
    date: "2025-09"
    scale:
      params_total: "Qwen3-class / LLM serving & RL parity suites"
      precision: "bf16/fp16"
    outcome: positive
    metric: "batch_size_invariance_and_rl_stability"
    delta: "Proved standard GPU kernels are typically run-to-run deterministic and traced real LLM nondeterminism to batch-size-dependent reduction trees; static-tile batch-invariant RMSNorm, matmul, and attention achieved exact bitwise invariance across batch sizes at ~20%+ kernel latency overhead"
    notes: "Key enabler for exact on-policy RL (zero train-infer KL drift) and reproducible loss-spike bisecting."
    source_url: "https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/"
    locator: "Full technical blog post & benchmarks"
  - source_label: "thinking-machines-lab/batch_invariant_ops (Official PyTorch Library)"
    date: "2025-09"
    scale:
      params_total: "PyTorch / Triton / vLLM integration"
      precision: "bf16/fp16/fp32"
    outcome: positive
    metric: "open_source_implementation"
    delta: "Provided drop-in torch.Library overrides enforcing fixed reduction orders for RMSNorm, matmul, and attention without rewriting model code"
    notes: "Backward atomicAdd in FlashAttention and NCCL collective trees must also be pinned separately for full training determinism."
    source_url: "https://github.com/thinking-machines-lab/batch_invariant_ops"
    locator: "README & batch_invariant_ops/"
assumptions:
  relies_on:
    - "Willingness to accept ~15%-25%+ kernel throughput slowdown relative to heuristic-tuned cuBLAS/FlashAttention defaults"
    - "Companion determinism controls for backward atomicAdd (e.g., FlashAttention deterministic mode), NCCL algorithms, and RNG seeding"
  why_it_stalled: "Heuristic GPU libraries optimize aggressively for wave quantization and Split-K/Stream-K SM saturation at arbitrary batch shapes; locking a single batch-independent reduction tree sacrifices occupancy at skewed batch sizes (small decode batches or huge ragged prefills)."
sources:
  - title: "Defeating Nondeterminism in LLM Inference (Thinking Machines Lab)"
    url: "https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/"
    kind: blog
  - title: "batch_invariant_ops Official Repository"
    url: "https://github.com/thinking-machines-lab/batch_invariant_ops"
    kind: repository
---

## Problem & Motivation

Engineers routinely blame LLM nondeterminism on "GPU concurrency races + floating-point non-associativity." Thinking Machines Lab (Horace He et al., Sept 2025) demonstrated that almost **no** standard forward kernel behaves randomly run-to-run at fixed shapes. The real culprit is **lack of batch invariance**:
- Standard `cuBLAS` / `Triton` matmuls dynamically pick **Split-K / Stream-K** reduction layouts depending on batch size `M`.
- Standard `RMSNorm` switches reduction parallelism across warps/blocks when batch rows change.
- Standard `FlashAttention` chooses dynamic **Split-KV** counts depending on total batch + sequence length.

Because floating-point addition is non-associative (`(a + b) + c ≠ a + (b + c)`), changing a sequence's batch neighbors shifts its output logits silently—destroying **exact train-infer parity in on-policy RL**, breaking **A/B eval reproducibility**, and preventing **exact micro-batch replay when bisecting frontier loss spikes**!

## Mechanism & Clean-Room Architecture

Achieve bitwise invariance across *any* batch composition (`batch_size = 1` vs `batch_size = 64` or packed vs unpacked) by pinning **every reduction operator** to a fixed, batch-independent tile size and summation tree:

1. **Batch-Invariant `RMSNorm`:** Assign **1 CTA (or fixed warp tree) per token row** with fixed loop stride along `D` regardless of `B * S`. Avoid data-parallel reductions split across multiple CTAs per row when `B * S` is small!
2. **Batch-Invariant Matmul (`GEMM`):** Disable shape-dependent `Split-K` and `Stream-K` heuristics. Always execute a **single fixed `(BM, BN, BK)` kernel configuration** accumulating strictly sequentially along `K` for every `(m, n)` output element—independent of `M`!
3. **Batch-Invariant Attention:** Use a **fixed KV chunk size** (never scaling split count dynamically with batch size or `num_splits = num_sms // (B * H)`) and reduce partial LSE/output accumulators in **strict sequential KV order**.
4. **Drop-In Interception (`torch.Library`):** Override PyTorch ATen dispatch (`aten::mm`, `aten::addmm`, `aten::bmm`, `RMSNorm`, `SDPA`) cleanly via `set_batch_invariant_mode(True)` context managers so model code stays untouched.

```python
import torch

# Conceptual drop-in override using fixed K-tile reduction order (via Triton / torch.Library)
def batch_invariant_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
    """Exact same reduction tree per row regardless of batch size B."""
    orig_shape = x.shape
    rows = x.reshape(-1, orig_shape[-1]).float()
    # Production Triton kernel assigns 1 fixed reduction tree per row with fixed BLOCK_D
    inv_rms = torch.rsqrt((rows * rows).mean(dim=-1, keepdim=True) + eps)
    return (rows * inv_rms * weight.float()).to(x.dtype).reshape(orig_shape)

# Usage pattern with thinking-machines-lab/batch_invariant_ops:
# from batch_invariant_ops import set_batch_invariant_mode
# with set_batch_invariant_mode(True):
#     out_bs1 = model(x[:1])
#     out_bs8 = model(x[:8])
#     assert torch.equal(out_bs1, out_bs8[:1])  # BITWISE EQUAL!
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Backward Pass Still Has `atomicAdd`:** Forward batch invariance alone does *not* make training deterministic! `FlashAttention` backward (`dQ` atomic adds), `embedding` backward (`scatter_add_`), and `NCCL` ring/tree switches remain nondeterministic unless paired with `deterministic=True` backward kernels and pinned `NCCL_ALGO` / `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- **Throughput Tax (~20%+):** Disabling `Split-K`/`Stream-K` hurts GPU utilization specifically when `M` is small (e.g., short decode batches or tiny micro-batches) where there aren't enough `(M/BM) * (N/BN)` output tiles to fill all 132 H100 SMs.
- **Hidden Divergence From `torch.compile`:** Inductor can fuse reductions or pick autotuned Split-K Triton configs *around* your overrides if applied outside `fullgraph` tracing—always test bitwise parity **after** compilation, not only in eager mode!
- **Tensor-Parallel / Pipeline-Parallel Reduction Order:** Changing `TP` or `grad_accum_steps` still changes reduction grouping across ranks/micro-batches unless accumulation trees are explicitly canonicalized (e.g., pairwise reduction in FP32).
- **Misdiagnosis of Benign Rounding vs SDC:** Bitwise equality checks are an extraordinary tool for **silent data corruption (`SDC`) forensics**—run a quick batch-invariant check on suspected bad GPUs to distinguish real hardware bit flips from benign cuBLAS heuristics!

## Knobs & Hyperparameters

| Knob | Typical Range | Effect & Tuning Rule |
|---|---|---|
| `batch_invariant_mode` | `False` (max MFU pre-train) / `True` (RL, debug, eval) | Toggle on selectively for on-policy RL, eval scoring, or spike forensics. |
| `CUBLAS_WORKSPACE_CONFIG` | `:4096:8` | Locks cuBLAS workspace memory for deterministic GEMM algorithms. |
| `flash_attn_deterministic` | `True` (debug) | Eliminates `dQ` backward `atomicAdd` nondeterminism at minor bwd cost. |
| `fixed_split_size` (Attn) | Fixed constant (e.g. `256` tokens) | Keeps KV reduction tree identical across varying batch/query counts. |
| `NCCL_ALGO` | `Ring` (pinned) | Prevents NCCL from flipping between `Ring` and `Tree` across dynamic world sizes. |

## 100-Step Smoke Test

1. Run identical prompt tokens twice: once as `[1, S]` (`bs=1`) and once padded/concatenated inside `[8, S]` (`bs=8`). Assert `torch.equal(logits_bs1[0], logits_bs8[0])` is **`True`** (exact bitwise match, zero tolerance!).
2. Measure throughput delta on your exact `(B, S)` workload to budget the latency tax accurately before turning it on fleet-wide.
3. For training runs, verify 2 independent launches with identical seed produce bitwise-identical loss and `grad_norm` over 100 steps.

## When NOT to Use

- Do **not** blindly leave `batch_invariant_ops` enabled on massive compute-bound pre-training runs where a ~20% throughput penalty costs millions in GPU hours and slight floating-point noise is statistically harmless—enable it for **RL parity, eval harnesses, SDC tests, and spike reproducers**.
- Do **not** expect bitwise parity if you mix asynchronous atomic overlaps (`async-tp-gemm-comm-overlap`).
