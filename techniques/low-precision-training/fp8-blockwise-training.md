---
id: fp8-blockwise-training
name: Fine-Grained Blockwise / Tilewise FP8 Pre-training
hardware_backends: [cuda-hopper-blackwell]
category: low-precision-training
modalities:
  - text
  - vision
  - multimodal
era: 2024
summary: "Quantizes activations per 1x128 tile and weights per 128x128 block in E4M3 FP8 with online scaling and periodic FP32 Wgrad/accum promotion, closing the BF16-to-FP8 loss gap at frontier scale while nearly doubling GEMM throughput."
optimizes:
  - systems-throughput
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - DeepSeek-V3 FP8
  - Sub-Channel FP8
  - Tilewise FP8
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - stability
blast_radius: distributed-kernel
symptoms_addressed:
  - fp8-fp4-underflow-nan
  - low-mfu
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - qk-norm
    - aux-loss-free-moe-balancing
  conflicts_with:
    - compressed-activation-checkpointing-actnn
    - fp8-delayed-vs-current-scaling-recipes
  evolved_from:
    - bf16-master-weights-stochastic-rounding
observations:
  - source_label: "DeepSeek-V3 Technical Report"
    date: "2024-12"
    scale:
      params_total: "16B-671B MoE"
      tokens: "14.8T"
      precision: "fp8 (E4M3)"
      hardware: "H800"
    outcome: positive
    metric: "relative_loss_error_vs_bf16"
    delta: "< 0.25% relative loss difference vs BF16 baseline on 16B & 230B ablations, successfully trained 671B across 14.8T tokens"
    notes: "Critical hardware detail: Hopper Tensor Core FP8 MMA accumulates internally at ~14-bit mantissa precision; promoting to CUDA-core FP32 registers every 4 MMA tiles (N_C=128) eliminated residual precision drift."
    source_url: "https://arxiv.org/abs/2412.19437"
    locator: "Section 3.3, Figure 6-7"
sources:
  - title: "DeepSeek-V3 Technical Report"
    url: "https://arxiv.org/abs/2412.19437"
    kind: report
---

## Mechanism

Coarse per-tensor FP8 scaling fails when a few extreme activation outlier channels stretch the entire tensor's dynamic range, crushing normal values to zero. Fine-grained blockwise FP8 isolates outliers locally:
1. **Activations**: quantized per `1 x 128` token-group tile (online max-abs scaling, no delayed-scaling history lag).
2. **Weights**: quantized per `128 x 128` block.
3. **High-precision islands**: keep embeddings, output `lm_head`, MoE gating routers, normalization layers, and attention operators in BF16/FP32.
4. **Accumulator promotion**: on Hopper (`sm_90`), promote Tensor Core FP8 MMA partial sums to FP32 CUDA-core registers every 128 K-elements to bypass Hopper's limited internal FP8 WGMMA accumulation precision.

## Minimal Clean-Room Pseudocode

```python
import torch

def quantize_tile_1x128_e4m3(x: torch.Tensor, tile: int = 128, fp8_max: float = 448.0):
    # x: [M, K], K divisible by 128
    M, K = x.shape
    x_t = x.view(M, K // tile, tile)
    amax = x_t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / fp8_max
    q = (x_t / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return q.view(M, K), scale.squeeze(-1)  # scales: [M, K // 128]
```

## Hyperparameter Knobs & Safe Defaults

- Use **E4M3** for forward activations, weights, *and* backward activation gradients (enabled by fine-grained online tile scaling; eliminates needing lower-mantissa E5M2).
- Keep master weights and optimizer moments in BF16/FP32 (DeepSeek-V3 stores optimizer states in BF16 and master weights in FP32).

## 100-Step Smoke Test

- Run a 200-step A/B against BF16 on the exact same data seed: relative training loss divergence should remain `< 0.3%` and grad norms should track BF16 closely without NaN underflow.

## Tradeoffs, Failure Modes & Scale Behavior

- Requires custom fused quantization + GEMM epilogue kernels (e.g., DeepGEMM / TransformerEngine blockwise) to avoid memory-bandwidth overhead from writing out scales.
- On Hopper without periodic FP32 promotion (`N_C = 128`), long K-dimension GEMMs can accumulate up to 2% relative error—a silent trap if using naive FP8 GEMM calls.
