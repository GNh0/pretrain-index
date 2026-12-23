---
id: cuda-graphs-and-expandable-segments
name: "CUDA Graphs in Training Loops & Virtual-Memory Allocator Defragmentation (expandable_segments)"
hardware_backends: [cuda-ampere-ada]
category: memory-activation-kernels
modalities:
  - modality-agnostic
era: 2023
summary: "Captures static per-layer or full-iteration GPU kernel graphs to replay thousands of ops with a single CPU launch (eliminating Python/CUDA dispatch bubbles), paired with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to back contiguous virtual address ranges with dynamic physical pages and prevent caching-allocator fragmentation OOMs."
optimizes:
  - systems-throughput
  - stability
evidence_tier: T3_production_adopted
aliases:
  - CUDA Graphs
  - Full-Step Graph Capture
  - expandable_segments
  - VMM Allocator Defragmentation
  - PYTORCH_CUDA_ALLOC_CONF
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: optimizer-loop
symptoms_addressed:
  - low-mfu
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - fused-transformer-block-kernels-liger
    - flash-attention-training-backward
    - pipeline-parallelism-1f1b-interleaved
  conflicts_with:
    - zero-offload-infinity-cpu-nvme
  evolved_from: []
observations:
  - source_label: "PyTorch CUDA Semantics Documentation"
    date: "2024-01"
    scale:
      params_total: "General PyTorch multi-GPU training"
      precision: "bf16/fp8/fp32"
    outcome: positive
    metric: "fragmentation_oom_and_launch_overhead"
    delta: "CUDA Graphs eliminate per-kernel CPU launch latency while expandable_segments:True eliminates caching-allocator external fragmentation across variable-length workloads"
    notes: "Standard production flags across PyTorch, TorchTitan, and Megatron-Core."
    source_url: "https://pytorch.org/docs/stable/notes/cuda.html"
    locator: "CUDA Graphs & Memory Management (expandable_segments)"
  - source_label: "NVIDIA Megatron-LM / Megatron-Core CUDA Graphs"
    date: "2024-08"
    scale:
      params_total: "Production LLM pre-training (TP/PP/FP8)"
      precision: "bf16/fp8"
    outcome: positive
    metric: "small_microbatch_step_latency"
    delta: "Per-layer and full-iteration CUDA Graph capture removes Python/dispatcher bubbles that otherwise starve GPUs under FP8/small micro-batches and heavy Transformer Engine launches"
    notes: "Mutually exclusive with dynamic layer-level activation CPU offloading."
    source_url: "https://github.com/NVIDIA/Megatron-LM"
    locator: "megatron/core/transformer/cuda_graphs.py"
  - source_label: "modded-nanogpt PR #360 (Record #92, Aug 2026)"
    date: "2026-08"
    scale:
      params_total: "GPT-2 124M speedrun (8×H100)"
      precision: "bf16/fp8"
    outcome: positive
    metric: "full_step_wall_clock"
    delta: "Full CUDA-graph capture of the entire training step + optimizer + FP8 weight refresh contributed to dropping the 8×H100 speedrun record to 39.914s (-34.0s / -46% combined with algorithmic/FP8 upgrades)"
    notes: "Demonstrates how extreme fast-step regimes become entirely CPU-launch bound without graph capture."
    source_url: "https://github.com/KellerJordan/modded-nanogpt/pull/360"
    locator: "PR #360 description & timing table"
assumptions:
  relies_on:
    - "Static tensor shapes, fixed memory addresses, and zero host-device synchronization inside captured regions"
    - "Separate dedicated memory pool (or shared graph pool) preserving buffer lifetimes across replays"
    - "CUDA Virtual Memory Management (VMM) driver support (CUDA 11.4+ / PyTorch 2.1+) for expandable_segments"
  why_it_stalled: "Any dynamic sequence length, token-dropping MoE shape change, host `.item()` call, or NCCL teardown breaks graph capture silently or crashes replay; per-graph private memory pools can also balloon HBM if dozens of distinct shapes are captured."
sources:
  - title: "PyTorch CUDA Semantics: CUDA Graphs & Memory Management"
    url: "https://pytorch.org/docs/stable/notes/cuda.html"
    kind: docs
  - title: "NVIDIA Megatron-LM Repository"
    url: "https://github.com/NVIDIA/Megatron-LM"
    kind: repository
  - title: "modded-nanogpt PR #360 (Full-Step CUDA Graph Record)"
    url: "https://github.com/KellerJordan/modded-nanogpt/pull/360"
    kind: pull_request
---

## Problem & Motivation

Two silent systems pathologies degrade long pre-training runs even when every individual kernel is optimal:
1. **CPU Dispatch Bubbles:** Fast FP8 Tensor Cores and small micro-batches (`<50 µs` kernels) execute *faster than Python + PyTorch autograd can launch them*. GPUs sit idle between kernels waiting for CPU dispatch, capping MFU well below theoretical peaks.
2. **Caching-Allocator Fragmentation OOMs:** When sequence lengths, MoE token counts, or checkpointing allocations vary slightly, PyTorch's caching allocator accumulates un-mergeable free gaps across fixed memory blocks—crashing with `CUDA out of memory` even when `nvidia-smi` or `reserved - allocated` reports **15–30 GB free**!

**CUDA Graphs** eliminate CPU dispatch overhead, while **`expandable_segments:True`** eliminates allocator fragmentation via CUDA Virtual Memory Management (`cuMemMap`).

## Mechanism & Clean-Room Architecture

1. **CUDA Graphs (Capture Once, Replay in Microseconds):**
   - Run 3–5 **warmup steps** on a side stream so cuBLAS handles, NCCL buffers, Triton JIT, and lazy optimizer states are allocated and stable.
   - Wrap the static region (one `TransformerBlock`, the full forward+backward, or the *entire* training + optimizer step!) inside `with torch.cuda.graph(g, pool=shared_pool):`.
   - On subsequent steps, `.copy_()` new input tensors into **the exact same static input buffers**, then call `g.replay()`—launching thousands of GPU kernels (and even static NCCL collectives!) in a single CPU syscall!
2. **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`:**
   - Instead of requesting rigid fixed-size physical chunks from `cudaMalloc`, PyTorch reserves huge **virtual** address spans up front and maps physical 2MB/20MB pages on demand as tensors grow—and unmaps/remaps freed gaps cleanly to satisfy large contiguous allocations without expensive `empty_cache()` stalls or OOM crashes!

```python
import os
import torch

# Set BEFORE importing/initializing CUDA context!
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def capture_and_replay_example(model, opt, static_x, static_y, static_lr_tensor):
    # 1. Warmup on side stream (critical so cuBLAS/NCCL/Triton allocate lazily outside capture!)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            opt.zero_grad(set_to_none=False)  # keep grad buffer addresses STATIC!
            loss = model(static_x, static_y)
            loss.backward()
            opt.step()
    torch.cuda.current_stream().wait_stream(s)

    # 2. Capture full training step into one CUDA Graph
    g = torch.cuda.CUDAGraph()
    opt.zero_grad(set_to_none=False)
    with torch.cuda.graph(g):
        # Use 0-D GPU tensor for LR/step scalars so LR schedules mutate WITHOUT recapture!
        for pg in opt.param_groups:
            pg["lr"].copy_(static_lr_tensor) if isinstance(pg["lr"], torch.Tensor) else None
        static_loss = model(static_x, static_y)
        static_loss.backward()
        opt.step()

    def train_step(x_new, y_new, lr_val: float):
        static_x.copy_(x_new)
        static_y.copy_(y_new)
        static_lr_tensor.fill_(lr_val)  # static GPU pointer update!
        g.replay()
        return static_loss  # read lazily every N steps to avoid host sync!
    return train_step
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **`zero_grad(set_to_none=True)` Breaks Capture:** Setting grads to `None` changes buffer addresses and forces allocator calls inside capture! Always use `set_to_none=False` inside CUDA-graphed optimizer loops.
- **Silent Frozen Hyperparameters (`lr`, `wd`, `step`):** If `lr` is a Python `float`, CUDA Graph **bakes step-0's LR forever**—or if Adam's bias-correction `step` is a Python `int`, it never increments! Store dynamic scalars (`lr`, `wd`, `step`) as **static 0-D GPU tensors** updated in-place via `.fill_()` before `g.replay()` (or PyTorch `capturable=True`).
- **Private Memory-Pool Explosion:** Capturing `N` distinct graphs (e.g., per layer + per micro-batch shape) with independent pools pins separate memory for each graph. Always pass a **shared `pool=torch.cuda.graph_pool_handle()`** across non-overlapping graphs to reuse intermediate scratchpads!
- **MoE Dynamic Token Shapes:** Dropless MoE routing produces different token counts per expert every step, crashing replay unless padded/bucketed (`masked_grouped`) or confining graph capture strictly to static attention/norm/router subgraphs.
- **Silent NCCL Hang / Deadlock:** Capture order and collective execution count across *every* rank must match identically; capturing on a single rank while another runs eager hangs immediately.
- **Env Var Timing for `expandable_segments`:** Must be set in the environment **before** CUDA initializes (`import torch` alone is fine, before first GPU tensor allocation). Note: older CUDA Graph + `expandable_segments:True` pairings had driver bugs on early PyTorch 2.x; test on your exact CUDA/PyTorch version!

## Knobs & Hyperparameters

| Knob | Typical Range | Effect & Tuning Rule |
|---|---|---|
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | Set globally for variable-shape/MoE/packing runs; verify compatibility with CUDA Graphs. |
| `graph_granularity` | `per_layer` / `full_step` | `per_layer` (Megatron) handles PP/dynamic loops easily; `full_step` maximizes speed when everything is static. |
| `graph_pool` | Shared `graph_pool_handle()` | Prevents HBM duplication across sequential captured layers. |
| `warmup_steps` | `3 – 5` | Ensures lazy cuBLAS/Triton/NCCL initializations complete outside capture. |
| `opt_capturable` | `True` (with tensor `lr/step`) | Ensures AdamW bias correction reads GPU tensor `step` rather than baked Python ints. |

## 100-Step Smoke Test

1. Verify **loss, gradient norm, AND LR decay** over 20 steps match an identical eager run to `< 1e-4` (explicitly catching frozen Python `lr` / `step` / `rng` bugs!).
2. Monitor `torch.cuda.memory_reserved()` and `torch.cuda.max_memory_allocated()` across steps 10–100: both must stay **completely flat** after capture.
3. For `expandable_segments:True`, stress-test with random fluctuating sequence lengths `[1024..8192]` for 50 steps confirming zero fragmentation OOM or `empty_cache()` stalls.

## When NOT to Use

- Do **not** wrap regions containing CPU-GPU syncs (`.item()`, `grad_clip` host checks, dynamic `if loss > threshold`), variable unpadded shapes, or `zero-offload-infinity-cpu-nvme` layer-level activation offload.
- On huge-batch `BF16` frontier runs where every kernel lasts `> 500 µs` (completely GPU-compute-bound), CUDA Graphs give negligible speedup while complicating debugging—keep `expandable_segments:True` enabled, skip graph capture.
