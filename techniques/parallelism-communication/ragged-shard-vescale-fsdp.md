---
id: ragged-shard-vescale-fsdp
name: "veScale-FSDP & RaggedShard: Zero-Copy Sharding for Blockwise Quantization & Matrix Optimizers"
hardware_backends: [cuda-ampere-ada]
category: parallelism-communication
modalities:
  - modality-agnostic
era: 2026
summary: "Replaces rigid 1D/row-major tensor parameter sharding in FSDP with RaggedShard — a flexible block- and structure-preserving shard layout that enables zero-copy FSDP execution alongside blockwise quantization (FP8/NVFP4) and non-element-wise matrix optimizers (Muon, Shampoo). Yields +5% to +66% throughput and -16% to -30% memory vs existing FSDP across tens of thousands of GPUs."
optimizes:
  - systems-throughput
  - stability
evidence_tier: T2_single_ablation
aliases:
  - veScale-FSDP
  - RaggedShard
  - Block-Preserving FSDP Sharding
scale_regimes:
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
    - muon-optimizer
    - shampoo-and-soap-preconditioning
    - fp8-blockwise-training
    - nvfp4-fp4-pretraining
  conflicts_with: []
  evolved_from:
    - zero-fsdp-sharding
observations:
  - source_label: "veScale-FSDP: Flexible and High-Performance FSDP at Scale (ByteDance Seed, arXiv:2602.22437)"
    date: "2026-04"
    scale:
      params_total: "Scales to tens of thousands of GPUs"
      precision: "bf16/fp8"
    outcome: positive
    metric: "throughput_and_hbm_memory"
    delta: "+5% to +66% throughput and -16% to -30% peak memory vs existing FSDP baselines via RaggedShard zero-copy sharding"
    notes: "Unlocks zero-copy compatibility with block-wise quantization and non-element-wise optimizers such as Shampoo and Muon (v3 Apr 2026)."
    source_url: "https://arxiv.org/abs/2602.22437"
    locator: "Abstract & Evaluation (v3 Apr 2026)"
  - source_label: "veScale: A Flexible, Eager-Mode Framework for Hyperscale LLM/RL (arXiv:2509.07003)"
    date: "2025-09"
    scale:
      params_total: "Hyperscale PyTorch LLM/RL training"
      precision: "bf16/fp8"
    outcome: positive
    metric: "speedup_and_code_complexity"
    delta: "Up to 2.2x speedup vs TorchTitan with -78.4% code complexity via eager SPMD and single-device-equivalent distributed RNG"
    notes: "Companion framework housing veScale-FSDP (github.com/volcengine/veScale)."
    source_url: "https://arxiv.org/abs/2509.07003"
    locator: "Abstract"
assumptions:
  relies_on:
    - "Modern PyTorch FSDP2 / DTensor-style per-parameter or structured sharding hooks rather than legacy flat-buffer concatenation"
    - "Optimizer and quantization kernels that consume whole quantization blocks or whole 2D matrices per owner rank"
  why_it_stalled: "Standard FSDP1 flat-parameter sharding splits tensors at arbitrary element offsets across ranks, slicing right through 128x128 FP8 quantization tiles and tearing apart 2D weight matrices required intact by Muon/Shampoo — forcing extra AllGather/padding/copy buffers that wipe out sharding savings."
sources:
  - title: "veScale-FSDP: Flexible and High-Performance FSDP at Scale"
    url: "https://arxiv.org/abs/2602.22437"
    kind: paper
  - title: "veScale: A PyTorch Native Framework for Scaling LLMs"
    url: "https://arxiv.org/abs/2509.07003"
    kind: paper
  - title: "volcengine/veScale Repository"
    url: "https://github.com/volcengine/veScale"
    kind: repository
---

## Mechanism

Classic FSDP1 flattens all parameters into a single 1D buffer and slices it into equal contiguous chunks (`numel / W`). FSDP2 (`DTensor`) moves to per-parameter dimension-0 sharding (`dim=0`). Both layouts **break silently or incur heavy extra copies** when paired with two frontier training staples:

1. **Block-wise Quantization (FP8 `128×128`, MXFP8 `1×32`, NVFP4 `16×16`):** An arbitrary rank slice splits a quantization tile across two GPUs, forcing a full temporary copy / re-padding pass before every quantized collective.
2. **Non-Element-Wise Optimizers (`muon-optimizer`, `shampoo-and-soap-preconditioning`):** Element-wise AdamW updates each scalar independently, so arbitrary slicing is exact. Muon (Newton-Schulz orthogonalization) and Shampoo (Kronecker preconditioners) require **entire 2D matrices** intact on the owner rank — forcing ad-hoc extra `AllGather` communication or falling back to slower non-sharded optimizer buffers!

**`RaggedShard`** solves both by generalizing sharding from equal-byte tensor slicing to **structure-aligned, potentially unequal ("ragged") unit assignment** across ranks:

- **Unit-Atomic Partitioning:** Each shard owner receives an integer collection of *whole logical units* (e.g., whole 2D matrices for Muon/Shampoo, or aligned `128×128` / `1×32` blocks for FP8/MXFP8), greedy-balanced to minimize load imbalance across ranks.
- **Zero-Copy Views & Collectives:** Parameters, quantized scales, and optimizer states stay contiguous inside each rank's shard without runtime repack/reshape buffers, executing standard NCCL `AllGather` / `ReduceScatter` directly over packed ragged metadata.
- **Automatic Memory/Compute Balance:** Because ragged owners can vary slightly in element count, the planner bin-packs tensors across the global layer list so peak HBM and optimizer FLOPs remain balanced across all GPUs.

## Minimal Clean-Room Pseudocode

```python
from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class RaggedPlacement:
    rank: int
    param_names: List[str]
    total_elems: int

def plan_ragged_shard(named_shapes: List[Tuple[str, Tuple[int, ...]]], world_size: int, align_unit: str = "matrix"):
    """
    Greedy LPT (Longest Processing Time) bin-packing of atomic parameter units across ranks.
    Preserves whole 2D matrices for Muon/Shampoo (zero extra AllGather) or aligned blocks for FP8/NVFP4.
    """
    loads = [0] * world_size
    assignments = [[] for _ in range(world_size)]

    # Sort largest matrices/blocks first for tight worst-case balance
    items = []
    for name, shape in named_shapes:
        elems = 1
        for d in shape:
            elems *= d
        items.append((elems, name))
    items.sort(reverse=True)

    for elems, name in items:
        target = min(range(world_size), key=lambda r: loads[r])
        assignments[target].append(name)
        loads[target] += elems

    return [RaggedPlacement(r, assignments[r], loads[r]) for r in range(world_size)]
```

## Hyperparameter Knobs & Safe Defaults

- **Atomic shard unit:**
  - With **Muon / Shampoo / SOAP**: shard at **whole 2D matrix** granularity (use LPT bin-packing across all layers to keep optimizer step load within `< 5%` across ranks).
  - With **FP8 blockwise / NVFP4 (`without Muon`)**: align shard offsets to multiples of `128×128` (or `16×16` / `1×32`) tile elements so block scales never straddle ranks.
- **Padding / collective alignment:** Pad each rank's ragged flat packet only to the **max-loaded rank size** (`max(loads)`) once per communicator bucket so `AllGather` remains a single fused collective with negligible wasted bytes.
- **HSDP vs full FSDP:** When `world_size` is large (`10K+`) and individual matrices are large (e.g., `d_model = 8192`, `ffn = 28672`), pair RaggedShard with HSDP / sub-mesh sharding so every rank owns multiple matrices rather than leaving tail ranks empty.

## 100-Step Smoke Test

- Compare `veScale-FSDP (RaggedShard)` vs baseline single-rank / standard FSDP2 with **Muon** enabled for 20–100 steps: confirm parameter checksums match (`max_diff < 1e-5` in FP32) and **no** unexpected extra `AllGather` or `.contiguous()` allocation spikes appear in the profiler.
- Inspect `max(rank_elems) / mean(rank_elems)` across all ranks: imbalance should stay `<= 1.05` (otherwise switch to smaller atomic units or a wider layer pool).
- Track peak allocated HBM via `torch.cuda.max_memory_allocated()` — expect 16–30% lower peak footprint on copy-heavy quantized / matrix-optimizer stacks.

## Tradeoffs, Failure Modes & Scale Behavior

- **Extreme imbalance on tiny layer counts:** If a model has fewer total matrices than `world_size` (e.g., 32 layers across 4,096 GPUs), whole-matrix sharding leaves most ranks idle — fall back to HSDP replica sharding or split matrices only at block-aligned dimensions with distributed preconditioner support (`dion-and-dion2-distributed-orthonormalized`).
- **Checkpointing complexity:** Ragged shards have non-uniform per-rank byte lengths; always pair with a parallelism-agnostic checkpoint metadata format (`in-memory-p2p-and-unified-checkpointing` / DCP) so checkpoints reload cleanly across different cluster sizes.
