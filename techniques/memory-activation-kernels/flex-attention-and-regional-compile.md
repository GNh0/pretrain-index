---
id: flex-attention-and-regional-compile
name: "FlexAttention & torch.compile Regional Block Compilation"
hardware_backends: [cuda-ampere-ada, cuda-hopper-blackwell]
category: memory-activation-kernels
modalities:
  - modality-agnostic
era: 2024
summary: "Compiles pure-Python score_mod functions and sparse BlockMask definitions directly into fused FlashAttention-grade Triton kernels (supporting sliding windows, ALiBi, soft-capping, and packed document masks without S×S materialization), paired with per-block torch.compile regional compilation to cut JIT compile times by ~10× on repeated Transformer stacks."
optimizes:
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - FlexAttention
  - BlockMask
  - Regional Compilation
  - Per-Block Compile
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - low-mfu
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - document-packing-intra-doc-masking
    - sliding-window-and-hybrid-local-global-attention
    - logit-softcapping
    - alibi-linear-position-biases
    - fused-transformer-block-kernels-liger
  conflicts_with: []
  evolved_from:
    - flash-attention-training-backward
observations:
  - source_label: "FlexAttention (Dong et al., PyTorch Team, 2024)"
    date: "2024-12"
    scale:
      params_total: "GPT/Llama/Gemma/T5 attention variants (A100/H100)"
      seq_len: "1K-32K"
      precision: "bf16/fp16"
    outcome: positive
    metric: "kernel_throughput_and_expressivity"
    delta: "Matched high fractions of hand-tuned FlashAttention-2 throughput across diverse custom attention variants (soft-cap, ALiBi, sliding window, document masks) in ~10 lines of Python with zero S×S mask memory"
    notes: "BlockMask completely skips masked 128×128 tiles at runtime in both forward and backward passes."
    source_url: "https://arxiv.org/abs/2412.05496"
    locator: "Section 3-5, Table 1-3"
  - source_label: "PyTorch Regional Compilation Recipe (PyTorch Docs)"
    date: "2024-10"
    scale:
      params_total: "32-80 layer repeated Transformer stacks"
      precision: "bf16"
    outcome: positive
    metric: "jit_compile_time_reduction"
    delta: "Compiling one repeated TransformerBlock instead of the full unrolled model reduced torch.compile cold-start latency drastically while preserving identical compiled execution speed"
    notes: "Standard pattern in TorchTitan and modern pure-PyTorch pre-training loops."
    source_url: "https://docs.pytorch.org/tutorials/recipes/regional_compilation.html"
    locator: "Full recipe & benchmarks"
  - source_label: "TorchTitan (PyTorch Native LLM Pre-training)"
    date: "2024-10"
    scale:
      params_total: "8B-405B Llama-3 reference implementations"
      precision: "bf16/fp8"
    outcome: positive
    metric: "production_adoption"
    delta: "Adopted per-block torch.compile + FlexAttention as default composable primitives alongside FSDP2, TP, and PP"
    notes: "Avoids custom C++/CUDA forks when iterating on attention masks and packing layouts."
    source_url: "https://github.com/pytorch/torchtitan"
    locator: "README / model compilation helpers"
assumptions:
  relies_on:
    - "PyTorch 2.5+ with Triton compiler backend supporting FlexAttention backward codegen"
    - "Identical repeated module structure across layers for regional compile cache reuse"
    - "Sparse mask patterns expressible as block-level sparsity (BlockMask) + pointwise score_mod"
  why_it_stalled: "Hand-tuned Hopper/Blackwell CUTLASS kernels (FA3/FA4) still beat FlexAttention peak TFLOPs on plain causal attention, and dynamic BlockMask construction per micro-batch can add measurable host/GPU overhead when sequence packing shifts every step."
sources:
  - title: "Flex Attention: A Programming Model for Generating Optimized Attention Kernels"
    url: "https://arxiv.org/abs/2412.05496"
    kind: paper
  - title: "PyTorch Regional Compilation Recipe"
    url: "https://docs.pytorch.org/tutorials/recipes/regional_compilation.html"
    kind: docs
  - title: "TorchTitan: A PyTorch Native Platform for Training Generative AI Models"
    url: "https://github.com/pytorch/torchtitan"
    kind: repository
---

## Problem & Motivation

Whenever researchers invent a new attention bias or sparsity pattern—**logit soft-capping** (Gemma 2), **sliding-window + document packing**, **ALiBi**, **prefix-LM**, or **tree/multimodal causal masks**—PyTorch's eager `S × S` mask materialization blows up HBM and drops throughput by 3×–10×. Yet writing a bespoke FlashAttention CUDA/CUTLASS backward kernel takes weeks of expert effort.

Meanwhile, calling `torch.compile(model)` across a whole 80-layer LLM causes TorchDynamo/Inductor to unroll and trace every layer individually, exploding cold-start compile times to **15–45 minutes**. **FlexAttention + Regional Compilation** solves both bottlenecks purely in PyTorch.

## Mechanism & Clean-Room Architecture

1. **FlexAttention (`score_mod` + `BlockMask`):**
   - `score_mod(score, b, h, q_idx, kv_idx)` is an arbitrary pure-Python scalar transform compiled straight into the Triton register loop *after* `QK^T` and *before* online softmax—zero `S × S` HBM writes!
   - `create_block_mask(mask_mod, B, H, Q_LEN, KV_LEN)` precomputes a compact sparse block index indicating which `(128 × 128)` tiles are **completely masked** (skipped entirely), **fully unmasked** (fast unmasked tile path), or **partial** (evaluate `mask_mod` per element).
2. **Regional Compilation:** Wrap `layer.compile(...)` on *each* identical `TransformerBlock` instance inside the `ModuleList` rather than calling `model.compile()`. TorchDynamo recognizes identical bytecode + graph signatures across all `L` layers, **compiling the block once** and reusing the compiled Triton/C++ kernels across layers `0..L-1` (even when nested inside `FSDP2` or `PP`).

```python
import torch
from torch.nn.attention.flex_attention import flex_attention, create_block_mask

# 1. Compile FlexAttention once with custom soft-cap + sliding window + packed document isolation
def build_doc_sliding_mask_mod(doc_ids: torch.Tensor, window: int):
    def mask_mod(b, h, q_idx, kv_idx):
        causal = q_idx >= kv_idx
        in_window = (q_idx - kv_idx) <= window
        same_doc = doc_ids[b, q_idx] == doc_ids[b, kv_idx]
        return causal & in_window & same_doc
    return mask_mod

def make_softcap_score_mod(cap: float = 50.0):
    def score_mod(score, b, h, q_idx, kv_idx):
        return cap * torch.tanh(score / cap)
    return score_mod

flex_attn_compiled = torch.compile(flex_attention)

# 2. Regional Compilation: compile per repeated TransformerBlock, NOT whole model
def apply_regional_compile(model: torch.nn.Module):
    for layer_id, block in model.layers.items():
        # Reuse cached compiled graph across identical TransformerBlocks
        block.compile(fullgraph=True)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Forgetting `torch.compile` on `flex_attention`:** Calling eager `flex_attention(...)` without `torch.compile` falls back to a slow materialized path (or raises an error in older PyTorch versions). Always compile it—or compile the enclosing `TransformerBlock`.
- **`BlockMask` Recompilation Storm:** If `mask_mod` captures changing Python scalars (like dynamic `step` or sequence length) instead of tensors, Dynamo **recompiles from scratch on every change**. Pass dynamic `doc_ids` as a tensor and keep `S` bucketed/fixed.
- **Hidden Graph Breaks in Regional Compile:** A single `.item()`, `print()`, Python `dict` mutation, or unsupported custom autograd function inside a `TransformerBlock` breaks `fullgraph=True` or silently splits the graph into tiny slow regions. Always test with `fullgraph=True` first to catch breaks immediately.
- **`BlockMask` Build Cost vs Layer Reuse:** Build the `BlockMask` **once per micro-batch** outside the layer loop and pass it into all `L` Transformer blocks (or one per mask family in hybrid sliding/full models)—never rebuild `BlockMask` inside each layer!
- **Peak TFLOPs Gap vs FA3/FA4:** On Hopper/Blackwell, plain unmasked causal attention in `FA3`/`FA4` still runs ~10%–25% faster than FlexAttention Triton kernels because of hand-scheduled `WGMMA`/`UMMA` + warp specialization. Use `FlexAttention` for *custom/sparse* masks and `FA3/FA4` for plain causal/varlen layers.

## Knobs & Hyperparameters

| Knob | Typical Range | Effect & Tuning Rule |
|---|---|---|
| `BLOCK_SIZE` (`BlockMask`) | `128` (default) or `64` | Smaller blocks (`64`) skip more tiles in tight sliding windows/short packed docs at higher metadata cost. |
| `kernel_options` | `BLOCK_M/N`, `num_stages` | Autotune or override for head dim `64/128/256` if default backward register spills occur. |
| `fullgraph` | `True` (recommended) | Guarantees zero silent graph breaks inside compiled Transformer blocks. |
| `dynamic` | `False` (packed fixed `S`) | Fixed packed shapes yield maximum Triton speed; enable `True` only when sequence lengths vary continuously. |
| `compile_cache_size_limit` | `>= 16–32` | Prevents silent fallback to eager when hybrid models have multiple block signatures (e.g., dense vs MoE, SWA vs global). |

## 100-Step Smoke Test

1. Compare `flex_attention` output and gradients (`dQ, dK, dV`) against an explicit FP32 reference mask (`mask_mod` evaluated on full `[S, S]`) on random packed `doc_ids`; assert `max_abs_diff < 1e-2` (BF16) and zero NaNs on fully masked edge rows (e.g., padded tail tokens).
2. Run with `TORCH_LOGS="recompiles,graph_breaks"` for 20 steps: confirm **zero** graph breaks and **zero** recompilations after step 2.
3. Measure wall-clock cold-start compile time with regional compile vs whole-model `torch.compile`—expect ~5×–15× faster compilation.

## When NOT to Use

- Do **not** use `FlexAttention` for plain causal or standard `cu_seqlens` varlen attention on Hopper/Blackwell where `FA3` / `FA4` delivers peak hardware utilization out of the box.
- Avoid `block.compile` on blocks containing frequent CPU-GPU syncs, Python-side dynamic expert routing, or `zero-offload-infinity-cpu-nvme` layer-level activation offload hooks.
