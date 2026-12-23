---
id: zero-plusplus-quantized-collectives
name: "DeepSpeed ZeRO++ (qwZ, hpZ, qgZ Quantized Collectives)"
hardware_backends: [cuda-multi-node]
category: parallelism-communication
modalities:
  - modality-agnostic
era: 2023
summary: "Extends ZeRO Stage 3 with three communication-shrinking optimizations: block-quantized INT8 weight AllGather (qwZ, 2x less gather bytes), hierarchical secondary weight partitioning inside each node (hpZ, eliminating cross-node gather on repeated accesses), and quantized INT4/INT8 gradient All-to-All reduction (qgZ, up to 4x reduction) — cutting total ZeRO-3 communication volume by up to 4x on bandwidth-constrained clusters."
optimizes:
  - systems-throughput
evidence_tier: T2_single_ablation
aliases:
  - ZeRO++
  - qwZ
  - hpZ
  - qgZ
  - Quantized ZeRO-3
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: regime-dependent
trades_off:
  - stability
blast_radius: optimizer-loop
symptoms_addressed:
  - low-mfu
  - oom-activation-memory
edges:
  requires:
    - zero-fsdp-sharding
  synergizes_with:
    - rdma-congestion-control-rail-fabrics
    - quantized-optimizer-states-8bit
  conflicts_with: []
  evolved_from:
    - zero-fsdp-sharding
observations:
  - source_label: "ZeRO++: Extremely Efficient Collective Communication for Giant Model Training (Wang et al., Microsoft DeepSpeed, 2023)"
    date: "2023-06"
    scale:
      params_total: "GPT-style LLMs up to 175B on low- and high-bandwidth clusters"
      precision: "fp16/bf16 weights + int8/int4 comm"
    outcome: positive
    metric: "communication_volume_reduction"
    delta: "Cut collective communication volume by up to 4x vs baseline ZeRO-3 via qwZ (INT8 weight AllGather), hpZ (intra-node weight caching), and qgZ (quantized gradient All-to-All)"
    notes: "Largest throughput gains appear on clusters with slow inter-node interconnects or small batch sizes where ZeRO-3 AllGather/ReduceScatter are network-bound."
    source_url: "https://arxiv.org/abs/2306.10209"
    locator: "Abstract & Sections 3-5"
assumptions:
  relies_on:
    - "Inter-node bandwidth is significantly lower than intra-node NVLink/PCIe bandwidth (making AllGather/ReduceScatter the bottleneck)"
    - "Master weights and optimizer updates stay in full precision (FP32/BF16); quantization applies only on the wire during forward/backward collectives"
  why_it_stalled: "On FP8/FP4-native NVLink 5 / 400G-800G IB fabrics, weights are already moving at 8-bit/4-bit natively (or HSDP replicates weights per node anyway), reducing ZeRO++'s marginal win while blockwise INT8/INT4 quantization adds kernel overhead and subtle convergence risk."
sources:
  - title: "ZeRO++: Extremely Efficient Collective Communication for Giant Model Training"
    url: "https://arxiv.org/abs/2306.10209"
    kind: paper
  - title: "ZeRO: Memory Optimizations Toward Training Trillion Parameter Models"
    url: "https://arxiv.org/abs/1910.02054"
    kind: paper
---

## Mechanism

Standard ZeRO Stage 3 (`zero-fsdp-sharding`) shards weights, gradients, and optimizer states across all `N` GPUs, requiring **three expensive cross-node collectives** per step: a forward weight `AllGather` (`1×`), a backward weight `AllGather` (`1×`), and a backward gradient `ReduceScatter` (`1×`), totaling `3 × Ψ` elements communicated per GPU in BF16/FP16 (`6Ψ` bytes).

**ZeRO++** targets each collective independently without changing the optimizer's master-weight precision:

1. **`qwZ` (Quantized Weight `AllGather`):** Before gathering layer weights across GPUs for forward/backward matmuls, each rank runs **block-based symmetric quantization** (default FP16 → **INT8**) with per-block FP16 scaling factors, cutting `AllGather` payload by **2×**. Blocks are immediately dequantized back to FP16/BF16 for compute.
2. **`hpZ` (Hierarchical Weight Partitioning):** Keeps a secondary **full copy of the model's FP16/BF16 weights partitioned purely inside each node** (trading spare HBM for network bandwidth). During backward, GPUs fetch weights via ultra-fast **intra-node NVLink** instead of repeating the cross-node `AllGather`, eliminating `1× Ψ` of inter-node traffic entirely!
3. **`qgZ` (Quantized Gradient `ReduceScatter` via All-to-All):** Standard ring `ReduceScatter` accumulates quantized INT4/INT8 values repeatedly, compounding rounding error. **`qgZ`** switches to a **two-phase `All-to-All` quantized gather** where each chunk is quantized *once* (default **INT4/INT8** with blockwise scaling), transmitted, and accumulated in FP16/FP32 at the destination owner — cutting gradient communication by **2×–4×**.

## Minimal Clean-Room Pseudocode

```python
import torch

def blockwise_quant_int8(x: torch.Tensor, group_size: int = 128):
    """Symmetric blockwise INT8 quantization used conceptually in qwZ/qgZ."""
    flat = x.reshape(-1)
    pad = (group_size - flat.numel() % group_size) % group_size
    if pad:
        flat = torch.nn.functional.pad(flat, (0, pad))
    groups = flat.view(-1, group_size).float()
    # Compute scale per block; avoid divide-by-zero on dead blocks
    scale = (groups.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-12)
    q = torch.round(groups / scale).clamp(-127, 127).to(torch.int8)
    return q, scale.to(torch.float16), x.shape, pad

def blockwise_dequant_int8(q: torch.Tensor, scale: torch.Tensor, orig_shape, pad: int, dtype=torch.bfloat16):
    x = (q.float() * scale.float()).view(-1)
    if pad:
        x = x[:-pad]
    return x.view(orig_shape).to(dtype)
```

## Hyperparameter Knobs & Safe Defaults

- **`zero_quantized_weights` (`qwZ`):** Safe default `True` with block/group size `64–128` (`zero_hpz_partition_size = local_world_size`).
- **`hpZ` secondary partition:** Set `hpZ` group size equal to GPUs per NVLink node (typically `8`); disable `hpZ` if spare HBM cannot hold a node-local copy of BF16 weights (`2Ψ / 8` bytes per GPU).
- **`zero_quantized_gradients` (`qgZ`):** Test `INT8` before `INT4`! INT4 `qgZ` maximizes bandwidth savings (`4×`) but requires smaller block sizes and careful validation-loss tracking on sensitive late-stage annealing runs.
- **When to disable late:** Some teams turn off `qwZ`/`qgZ` during the final cooldown/annealing tokens (`mid-training-annealing-cooldown`) to match exact full-precision convergence.

## 100-Step Smoke Test

- Run 100 steps comparing ZeRO++ (`qwZ + hpZ + qgZ-INT8`) vs baseline ZeRO-3 at identical LR and data order:
  - Validation loss delta should stay within `< 0.01` nats.
  - Per-step gradient norm ratio `norm(grad_qgz) / norm(grad_fp16)` should stay inside `[0.97, 1.03]`.
  - Verify NCCL/wire byte counters show `~2×` smaller weight `AllGather` and `2–4×` smaller gradient reduction payloads.

## Tradeoffs, Failure Modes & Scale Behavior

- **Negative / neutral on ultra-fast fabrics:** When inter-node bandwidth is abundant (e.g., 400G/800G InfiniBand or FP8-native Blackwell clusters), quantization/dequantization CUDA kernel overhead can offset the communication speedup.
- **Double-quantization drift:** Never feed `qwZ`-quantized weights into an optimizer master update — keep master weights and Adam states in FP32, quantizing *only* transient wire copies.
- **INT4 gradient noise:** At small batch sizes or very low learning rates during cosine decay, INT4 `qgZ` quantization noise can create a subtle validation loss floor compared to BF16/FP32 reductions.
