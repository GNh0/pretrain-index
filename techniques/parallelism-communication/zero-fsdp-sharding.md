---
id: zero-fsdp-sharding
name: ZeRO (Stages 1-3) & FSDP / FSDP2 Parameter Sharding
hardware_backends: [cuda-ampere-ada]
category: parallelism-communication
modalities:
  - modality-agnostic
era: 2020
summary: "Eliminates redundant optimizer states (ZeRO-1), gradients (ZeRO-2), and model parameters (ZeRO-3 / FSDP) across data-parallel ranks via Reduce-Scatter and All-Gather collectives, enabling multi-hundred-billion training without heavy model-parallel code rewrites."
optimizes:
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - ZeRO-1
  - ZeRO-2
  - ZeRO-3
  - FSDP
  - FSDP2
  - HSDP
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: distributed-kernel
symptoms_addressed:
  - oom-activation-memory
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - adamw-decoupled
    - tensor-sequence-parallelism
    - selective-activation-checkpointing
  conflicts_with:
    - gradient-compression-powersgd-1bit-adam
  evolved_from: []
observations:
  - source_label: "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models (Rajbhandari et al., Microsoft)"
    date: "2020-11"
    scale:
      params_total: "100B+ (400 V100 GPUs)"
      precision: "fp16/fp32"
    outcome: positive
    metric: "memory_per_gpu_and_scaling"
    delta: "Cut per-GPU static model state memory asymptotically (as N_dp -> ∞) by 4x (ZeRO-1), 8x (ZeRO-2), and N_dp x (ZeRO-3) with identical communication volume to DDP for Stages 1-2 and 1.5x for Stage 3"
    notes: "For mixed-precision AdamW (16 bytes/param: 2B fp16 weight + 2B fp16 grad + 4B fp32 master + 8B fp32 m,v), ZeRO-1 alone eliminates 75% of static state memory."
    source_url: "https://doi.org/10.1109/sc41405.2020.00024"
    locator: "Section 3-5, Table 1-2"
  - source_label: "PyTorch FSDP (Zhao et al., Meta)"
    date: "2023-08"
    scale:
      params_total: "7B-1T (up to 512 A100 GPUs)"
      precision: "bf16"
    outcome: positive
    metric: "tflops_per_gpu_and_scalability"
    delta: "Sustained high MFU across 512 GPUs using overlapped prefetch All-Gather + Reduce-Scatter; Hybrid Sharded Data Parallel (HSDP: shard intra-node, replicate inter-node) drastically cut cross-node traffic"
    notes: "PyTorch FSDP2 later replaced FlatParameter with per-parameter DTensor sharding (dim-0), fixing torch.compile, mixed-precision, and partial-freezing friction."
    source_url: "https://doi.org/10.14778/3611540.3611569"
    locator: "Section 3-6, Figure 8"
sources:
  - title: "ZeRO: Memory optimizations Toward Training Trillion Parameter Models"
    url: "https://doi.org/10.1109/sc41405.2020.00024"
    kind: paper
  - title: "PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel"
    url: "https://doi.org/10.14778/3611540.3611569"
    kind: paper
---

## Mechanism

Standard Distributed Data Parallel (DDP) replicates the entire 16-byte-per-parameter mixed-precision AdamW state (`2B` BF16 weights + `2B` BF16 grads + `4B` FP32 master weights + `8B` FP32 moments) on every GPU. ZeRO/FSDP shards these states progressively across `N_dp` ranks:
- **ZeRO-1:** Shard FP32 master weights + optimizer states (`12B / N_dp`). Communication volume equals DDP (`2Ψ` elements/step, i.e., `4Ψ` bytes in BF16/FP16 or `8Ψ` bytes in FP32).
- **ZeRO-2:** Also shard gradients (`(12B + 2B) / N_dp`). Still `2Ψ` elements/step (`4Ψ` bytes in BF16/FP16).
- **ZeRO-3 / FSDP:** Also shard BF16 parameters (`16B / N_dp`), issuing an All-Gather just before each layer's forward and backward passes and freeing full weights immediately after (`3Ψ` elements/step, i.e., `6Ψ` bytes in BF16/FP16, overlapped with compute).
- **HSDP (Hybrid Sharded DP):** Shard weights/states within a fast NVLink domain (e.g., 8–64 GPUs) and run DDP All-Reduce across nodes to keep ZeRO-3 All-Gathers off slower inter-node fabrics.

## Minimal Clean-Room Pseudocode

```python
# PyTorch FSDP2 (per-parameter DTensor sharding — clean torch.compile compatibility)
from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
import torch

mp_policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
for block in model.layers:
    fully_shard(block, mp_policy=mp_policy, reshard_after_forward=True)
fully_shard(model, mp_policy=mp_policy)
```

## Hyperparameter Knobs & Safe Defaults

- **`reduce_dtype=torch.float32` (critical silent-divergence safeguard):** Always accumulate Reduce-Scatter gradients in FP32 across DP ranks; BF16 gradient reduction degrades convergence at large DP counts (`>= 64` GPUs) due to low mantissa precision.
- **`reshard_after_forward`:** Set `True` (ZeRO-3) when memory-bound; set `False` (ZeRO-2 equivalent) when weights fit comfortably and inter-node bandwidth is the bottleneck.
- **Gradient accumulation:** Skip Reduce-Scatter on micro-steps (`set_requires_gradient_sync(False)`) until the final micro-batch so you don't multiply communication by `grad_accum_steps`.

## 100-Step Smoke Test

- Profile 5 steps in PyTorch Profiler (`torch.profiler`) and inspect the NCCL stream: All-Gather for layer `l+1` must overlap with layer `l` GEMMs, and peak HBM should drop monotonically as `N_dp` doubles.

## Tradeoffs, Failure Modes & Scale Behavior

- **Optimizer coupling:** FSDP2 sharding slices 2D weight tensors along dim-0 (`DTensor`), which works seamlessly for elementwise `adamw-decoupled` but requires explicit full-matrix gather/scatter or distributed scheduling for matrix-level optimizers like `muon-optimizer`.
- Above `~1K–2K` GPUs, pure ZeRO-3 All-Gather latency exposes network bubbles; combine with **HSDP** or 3D parallelism (`tensor-sequence-parallelism` + `pipeline-parallelism-zero-bubble-dualpipe`).
