---
id: int8-switchback-jetfire-training
name: "INT8 Linear & Per-Block Quantized Training (SwitchBack & Jetfire)"
hardware_backends: [cuda-ampere-ada]
category: low-precision-training
modalities:
  - text
  - vision
  - multimodal
era: 2023
summary: "Enables 8-bit integer pre-training on hardware lacking native FP8 or favoring INT8 Tensor Core throughput: SwitchBack uses rowwise activation and channelwise weight INT8 GEMMs for forward and input-grad passes (keeping Wgrad high-precision), while Jetfire uses an end-to-end INT8 data flow with 32x32 per-block quantization to isolate outliers."
optimizes:
  - systems-throughput
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - SwitchBack
  - Jetfire INT8
  - INT8 Transformer Pretraining
  - Per-Block INT8 Training
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - stability
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
  - oom-activation-memory
  - fp8-fp4-underflow-nan
edges:
  requires:
    - fp32-precision-islands-and-wd-masks
  synergizes_with:
    - qk-norm
    - smooth-swiglu-fp8-outlier-mitigation
  conflicts_with:
    - fp8-delayed-vs-current-scaling-recipes
    - mxfp8-microscaling-pretraining
  evolved_from:
    - bf16-master-weights-stochastic-rounding
observations:
  - source_label: "SwitchBack (Wortsman et al., 2023)"
    date: "2023-04"
    scale:
      precision: "INT8 (Fprop/Dgrad) + BF16/FP16 (Wgrad)"
      hardware: "Ampere / A100-class GPUs"
    outcome: positive
    metric: "accuracy_parity_and_throughput_vs_bf16"
    delta: "Matched BF16 accuracy on large-scale vision-language pre-training while speeding up linear layers via INT8 row/channel GEMMs"
    notes: "Key empirical observation: weight gradients (Wgrad) are far more sensitive to INT8 outlier noise than forward or input-gradient GEMMs; keeping Wgrad in 16-bit preserves stability without losing most of the INT8 speedup."
    source_url: "https://arxiv.org/abs/2304.13013"
    locator: "Abstract & SwitchBack Linear Layer Experiments"
  - source_label: "Jetfire (Xi et al., 2024)"
    date: "2024-03"
    scale:
      precision: "INT8 data flow (32x32 per-block)"
    outcome: positive
    metric: "end_to_end_int8_training_accuracy_and_speed"
    delta: "Achieved accurate Transformer pre-training with full INT8 data flow across forward, Dgrad, Wgrad, and activations using 32x32 per-block quantization"
    notes: "Isolating activation and gradient outliers inside 32x32 tiles eliminates the need to fall back to BF16/FP16 for Wgrad, though it requires custom fused block-quantization kernels."
    source_url: "https://arxiv.org/abs/2403.12422"
    locator: "Abstract & Per-Block Quantization Methodology"
assumptions:
  relies_on:
    - "GPU hardware with high-throughput INT8 Tensor Cores (e.g., Ampere A100/RTX 3090/4090 or mobile/edge accelerators) where FP8 is unavailable or slower"
    - "Custom Triton/CUDA fused quantization and dequantization epilogue kernels to avoid HBM overhead"
  why_it_stalled: "On Hopper (SM 9.0) and Blackwell (SM 10.0+), native FP8/MXFP8 Tensor Cores match INT8 peak FLOPs while offering wider floating-point exponent range and standardized TransformerEngine software support, reducing the incentive to maintain custom INT8 block-quantized training kernels."
sources:
  - title: "Stable and low-precision training for large-scale vision-language models"
    url: "https://arxiv.org/abs/2304.13013"
    kind: paper
  - title: "Jetfire: Efficient and Accurate Transformer Pretraining with INT8 Data Flow and Per-Block Quantization"
    url: "https://arxiv.org/abs/2403.12422"
    kind: paper
---

## Problem & Motivation

Before Hopper introduced native FP8 Tensor Cores, **INT8** was the only widely deployed 8-bit matrix-multiply instruction on Ampere (`SM 8.0`) and consumer RTX GPUs, offering ~2× peak Tensor Core throughput over FP16/BF16. However, INT8 has **no exponent bits**—uniform integer quantization spaces levels linearly across `[-127, 127]`, meaning a single outlier channel destroys resolution for all remaining elements in a tensor.

Two complementary algorithms bridge INT8 training stability:
- **SwitchBack** keeps quantization simple and hardware-friendly (per-token activation scaling, per-channel weight scaling) and avoids INT8's hardest failure mode by computing weight gradients (`Wgrad`) in 16-bit.
- **Jetfire** pushes all the way to an **end-to-end INT8 data flow** (including `Wgrad` and saved non-linear activations) by adopting `32×32` 2D per-block quantization to localize outliers across both token and channel axes.

## Mechanism & Clean-Room Architecture

In **SwitchBack** linear layers (`Y = X W^T`):
1. **Forward (`Fprop`)**: Quantize activations `X` **row-wise** (per token) and weights `W` **column/channel-wise** (per output channel) to symmetric `INT8` (`[-127, 127]`). Run `int8 x int8 -> int32` GEMM and rescale output by `s_x[:, None] * s_w[None, :]`.
2. **Input Gradient (`Dgrad = dY @ W`)**: Quantize `dY` row-wise (global or per-token) and reuse quantized weights `W` (or transposed global scale).
3. **Weight Gradient (`Wgrad = dY^T @ X`)**: Keep in **BF16/FP16** to avoid variance and bias accumulation across long reduction dimensions (`B*T`).

In **Jetfire**:
1. Partition activations, weights, and gradients into **`32×32` 2D blocks**.
2. Quantize each block independently with its own scalar scale `s_{i,j} = max(|B_{i,j}|) / 127.0` inside fused CUDA/Triton kernels.
3. Because a `32×32` block is symmetric across rows and columns, the **same** quantized representation serves both forward and transposed backward GEMMs (`Fprop`, `Dgrad`, `Wgrad`), while non-linear layers operate directly on the INT8 block-scaled data flow.

```python
import torch

def int8_block32x32_quantize(x: torch.Tensor, block: int = 32):
    """Clean-room 2D per-block symmetric INT8 quantization (Jetfire-style)."""
    M, N = x.shape
    assert M % block == 0 and N % block == 0
    xb = x.float().view(M // block, block, N // block, block)
    amax = xb.abs().amax(dim=(1, 3), keepdim=True).clamp(min=1e-12)
    scale = amax / 127.0
    q = torch.round(xb / scale).clamp(-127, 127).to(torch.int8)
    return q.view(M, N), scale.squeeze(1).squeeze(2)  # scales: [M//32, N//32]

def switchback_row_col_int8_matmul(x: torch.Tensor, w: torch.Tensor):
    """Clean-room SwitchBack forward INT8 GEMM simulation (x: [M,K], w: [N,K])."""
    sx = x.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
    sw = w.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
    qx = torch.round(x.float() / sx).clamp(-127, 127).to(torch.int8)
    qw = torch.round(w.float() / sw).clamp(-127, 127).to(torch.int8)
    # In CUDA: int32 accumulation followed by fused fp32/bf16 epilogue rescale
    y_int32 = qx.to(torch.int32) @ qw.t().to(torch.int32)
    return (y_int32.float() * (sx * sw.t())).to(x.dtype)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **SwitchBack's asymmetric `Wgrad` trap**: Trying to quantize `Wgrad` with coarse per-token/per-channel scales degrades convergence sharply because extreme outlier tokens dominate the `B*T` contraction. SwitchBack's stability specifically relies on **not** doing INT8 `Wgrad` unless you move to 2D block scaling like Jetfire.
- **Unfused scale-broadcast epilogues kill speedups**: PyTorch `int32` outputs take 4 bytes/element; materializing `y_int32` to HBM before multiplying by `sx * sw` doubles memory traffic and wipes out Tensor Core gains. The epilogue must fuse `int32 -> fp32 * s_x * s_w -> bf16` inside registers (via CUTLASS/Triton).
- **Large-matrix requirement for INT8 ROI**: Quantization passes over `X` and `W` are memory-bandwidth-bound. SwitchBack explicitly notes that INT8 wins materialize only for large hidden dimensions / batch sizes (small models lose wall-clock speed vs BF16).
- **GLU / outlier channels**: SwiGLU/GEGLU layers exhibit sharp activation spikes that hurt uniform INT8 even more than FP8; consider keeping outlier-prone layers in 16-bit or pairing with `smooth-swiglu-fp8-outlier-mitigation`.

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `quant_scheme` | `SwitchBack` (row/col) or `Jetfire` (`32×32` block) | Use `Jetfire` only with fused 2D block kernels |
| `wgrad_precision` | `BF16/FP16` (SwitchBack) or `INT8 block` (Jetfire) | Never use coarse per-tensor INT8 for `Wgrad` |
| `int8_range` | `[-127, 127]` symmetric | Avoid `-128` to preserve odd-symmetric zero rounding |
| `min_matrix_dim` | `>= 1024–2048` | Smaller layers should stay BF16 to avoid launch/quant overhead |
| `high_prec_islands` | Norms, embeddings, `lm_head`, attention softmax | Keep in BF16/FP32 |

## 100-Step Smoke Test

- Verify exact unit-test alignment between your fused INT8 kernel and the reference BF16 linear layer (forward cosine similarity `> 0.999`, relative error `< 1–2%`).
- Measure **real wall-clock step time** vs BF16 at your exact target sequence length and batch size before committing to custom kernel maintenance—confirm quantization + transpose overhead doesn't eat the Tensor Core gain.

## When NOT to Use

- On Hopper (`SM 9.0`), Blackwell (`SM 10.0+`), or newer GPUs where native `FP8` / `MXFP8` delivers the same peak FLOPs with superior exponent dynamic range and turnkey library support.
- On tiny models (`< 300M`) where linear layers are memory-bound rather than compute-bound.
- In production stacks without dedicated kernel engineers able to maintain custom CUTLASS/Triton block-quantization kernels across PyTorch upgrades.
