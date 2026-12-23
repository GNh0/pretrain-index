---
id: fp8-delayed-vs-current-scaling-recipes
name: "FP8 Delayed Scaling vs. Current Per-Tensor Scaling Recipes"
hardware_backends: [cuda-hopper-blackwell]
category: low-precision-training
modalities:
  - text
  - vision
  - multimodal
era: 2022
summary: "Manages global per-tensor E4M3/E5M2 FP8 dynamic range either via DelayedScaling (sliding amax_history buffer in one tensor pass) or Float8CurrentScaling (live two-pass amax reduction). Delayed scaling minimizes HBM bandwidth overhead on Hopper GPUs but clips sudden spikes absent from history, whereas current scaling tracks spikes immediately at extra read/reduction cost."
optimizes:
  - systems-throughput
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - DelayedScaling
  - Float8CurrentScaling
  - Transformer Engine FP8
  - Per-Tensor FP8 Scaling
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: regime-dependent
trades_off:
  - stability
blast_radius: distributed-kernel
symptoms_addressed:
  - fp8-fp4-underflow-nan
  - low-mfu
  - oom-activation-memory
edges:
  requires:
    - fp32-precision-islands-and-wd-masks
  synergizes_with:
    - smooth-swiglu-fp8-outlier-mitigation
    - qk-norm
    - unit-scaling-low-precision
  conflicts_with:
    - fp8-blockwise-training
    - int8-switchback-jetfire-training
    - mxfp8-microscaling-pretraining
  evolved_from:
    - bf16-master-weights-stochastic-rounding
observations:
  - source_label: "Micikevicius et al. (FP8 Formats for Deep Learning)"
    date: "2022-09"
    scale:
      precision: "fp8 (E4M3 fwd / E5M2 bwd)"
    outcome: positive
    metric: "loss_and_accuracy_parity_vs_fp16_bf16"
    delta: "Matched FP16/BF16 training accuracy across CNNs and Transformers using per-tensor delayed scaling with hybrid E4M3/E5M2 formats"
    notes: "Established the hybrid format convention (E4M3 for weights and activations, E5M2 for gradients) and sliding amax_history delayed scaling to avoid an extra full-tensor reduction before every FP8 GEMM."
    source_url: "https://arxiv.org/abs/2209.05433"
    locator: "Abstract & Experiments (Delayed Scaling recipe)"
  - source_label: "NVIDIA TransformerEngine Reference Implementation"
    date: "2025"
    scale:
      precision: "fp8 (E4M3/E5M2)"
      hardware: "Hopper / Blackwell"
    outcome: mixed
    metric: "stability_vs_bandwidth_overhead"
    delta: "Float8CurrentScaling removes amax_history lag and spike clipping by computing live per-tensor amax, at the cost of an additional read/reduction pass compared to DelayedScaling"
    notes: "Current scaling is widely adopted as the safer default when activation magnitudes shift abruptly (e.g., mid-training data switches, LR restarts, or long runs) without jumping to blockwise/MXFP8 kernels."
    source_url: "https://github.com/NVIDIA/TransformerEngine"
    locator: "Repository README & recipe module (DelayedScaling, Float8CurrentScaling)"
assumptions:
  relies_on:
    - "Hopper (SM 9.0) or newer FP8 Tensor Core GEMMs with FP32 output accumulation"
    - "Stationary or slowly varying tensor activation maxima across consecutive steps (for DelayedScaling)"
    - "High-precision BF16/FP32 islands for norms, embeddings, lm_head, and softmax"
  why_it_stalled: "Coarse per-tensor scaling leaves a single outlier channel to stretch the dynamic range of the entire tensor, crushing normal values toward zero and causing late-stage instability on long trillion-token runs; modern frontier recipes increasingly shift to fine-grained blockwise (1x128/128x128) or hardware MXFP8 (1x32) scaling."
sources:
  - title: "FP8 Formats for Deep Learning"
    url: "https://arxiv.org/abs/2209.05433"
    kind: paper
  - title: "NVIDIA/TransformerEngine"
    url: "https://github.com/NVIDIA/TransformerEngine"
    kind: repository
---

## Problem & Motivation

IEEE-style 8-bit floating-point formats (`E4M3` with max magnitude `448.0` and 3 mantissa bits; `E5M2` with max magnitude `57344.0` and 2 mantissa bits) offer roughly 2× peak Tensor Core FLOPs over BF16 on Hopper-class GPUs and halve activation/weight GEMM operand bandwidth. However, neither format can directly hold raw Transformer activation or gradient distributions without dynamic rescaling: `E4M3` overflows immediately on activations exceeding `448`, while `E5M2` loses relative precision and underflows small gradients without scaling them into its representable range.

The core engineering trade-off for **per-tensor** FP8 scaling is how to obtain the scaling factor `s = FP8_MAX / amax(X)` before launching each FP8 cast:
- **Delayed scaling (`DelayedScaling`)** avoids scanning the input tensor twice by reading `amax` from a rolling window (`amax_history`) of prior iterations and computing the next scale asynchronously alongside the GEMM.
- **Current scaling (`Float8CurrentScaling`)** computes the exact `amax` of the current tensor right before casting, paying an extra read/reduction pass (unless fused or hidden by compute) to eliminate stale-scale clipping and overflow.

## Mechanism & Clean-Room Architecture

In **delayed scaling**, each quantized tensor slot (input `X`, weight `W`, grad-output `dY`) maintains a scalar `scale`, `scale_inv`, and a ring buffer `amax_history` of length `H` (typically `H = 1024`). During step `t`, the tensor is cast to FP8 using `scale[t-1]`, while the quantization kernel simultaneously updates the current step's `amax` via an atomic reduction (or epilogue reduction). At the optimizer/step boundary, `scale[t]` is updated from `max(amax_history)` (or `most_recent`) with a safety margin `2^margin`.

In **current scaling**, no history buffer is used for the active cast: the cast first reduces `amax = max(|X|)` over the live tensor, immediately computes `scale = (FP8_MAX / 2^margin) / clamp(amax, min=eps)` (optionally rounded to a power of two for exact exponent shifts), and writes quantized FP8 values plus `scale_inv`. Because `amax` is exact for the current tensor, a sudden spike in activation magnitude cannot clip past `FP8_MAX` or produce unexpected infinities/NaNs during the forward or backward pass.

Standard Transformer Engine recipes pair these scaling modes with the **hybrid format**: `E4M3` for forward activations and weights (better mantissa precision) and `E5M2` for backward gradients (wider dynamic range).

```python
import torch

class PerTensorFP8Scaler:
    """Clean-room illustration of DelayedScaling vs. CurrentScaling."""
    def __init__(self, history_len: int = 1024, margin: int = 0, fp8_max: float = 448.0):
        self.fp8_max = fp8_max
        self.margin = margin
        self.history = torch.zeros(history_len, dtype=torch.float32)
        self.scale = torch.tensor(1.0, dtype=torch.float32)
        self.idx = 0

    def _compute_scale(self, amax: torch.Tensor) -> torch.Tensor:
        target = self.fp8_max / (2.0 ** self.margin)
        safe_amax = amax.float().clamp(min=1e-12)
        return (target / safe_amax).clamp(min=1e-12, max=1e12)

    @torch.no_grad()
    def quantize_delayed(self, x: torch.Tensor, dtype=torch.float8_e4m3fn):
        # Single logical pass in fused kernel: cast with stale scale + record live amax
        q = (x.float() * self.scale).clamp(-self.fp8_max, self.fp8_max).to(dtype)
        scale_inv = 1.0 / self.scale
        cur_amax = x.detach().abs().amax().float()
        self.history[self.idx % self.history.numel()] = cur_amax
        self.idx += 1
        # Usually flushed once per step across all layers in a fused kernel
        self.scale = self._compute_scale(self.history.max())
        return q, scale_inv

    @torch.no_grad()
    def quantize_current(self, x: torch.Tensor, dtype=torch.float8_e4m3fn):
        # Two-pass logical flow: live amax reduction, then cast with exact scale
        cur_amax = x.detach().abs().amax().float()
        scale = self._compute_scale(cur_amax)
        q = (x.float() * scale).clamp(-self.fp8_max, self.fp8_max).to(dtype)
        return q, 1.0 / scale
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Distributed `amax` synchronization in `DelayedScaling`**: Under data parallelism or tensor parallelism, un-synchronized `amax_history` buffers drift across ranks and cause divergent scaling factors; conversely, issuing an all-reduce per layer destroys step time. Production engines batch all layers' `amax` values into a single packed vector and run one async reduction per step.
- **Hidden step-0 / checkpoint-resume spikes**: Resuming a run without persisting `amax_history` (or starting a new data mixture / LR restart under `DelayedScaling`) resets or invalidates scales, producing sudden clipping on the very first step after resume. `Float8CurrentScaling` eliminates this statefulness entirely.
- **Per-tensor outlier domination**: Even exact `Float8CurrentScaling` cannot rescue a tensor when one channel sits `100×–1000×` above the median; the global `amax` crushes typical values below FP8 subnormals. Pair with `smooth-swiglu-fp8-outlier-mitigation` or move to `fp8-blockwise-training` / `mxfp8-microscaling-pretraining`.
- **Single-pass fusion gap**: Pure PyTorch reference code makes delayed scaling look slower because `x.abs().amax()` is launched separately; delayed scaling only wins wall-clock speed when the `amax` reduction is fused directly into the FP8 cast kernel or the preceding LayerNorm/GELU/SwiGLU epilogue.
- **First/last layers & non-GEMM ops**: Keep embeddings, `lm_head`, router logits, RMSNorm/LayerNorm, and attention softmax in BF16/FP32 even when wrapping Transformer linear layers in FP8.

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `scaling_mode` | `delayed` (Hopper throughput) or `current` (safety) | Prefer `current` when debugging spikes or changing data domains mid-run |
| `fp8_format` | `HYBRID` (`E4M3` fwd / `E5M2` bwd) | `E4M3` max `448`; `E5M2` max `57344`; `E4M3`-only possible with `current` + outlier control |
| `amax_history_len` | `1024` (`DelayedScaling`) | `1` tracks immediately (noisy); `1024` smooths transient noise but lags growth |
| `amax_compute_algo` | `max` | `most_recent` reacts faster to drops but risks clipping spikes |
| `margin` | `0` | `1–2` bits reserves headroom against single-step growth in `DelayedScaling` |
| `reduce_amax` | `True` (across DP/TP group) | Keep `True` for exact TP replica consistency and deterministic scaling |

## 100-Step Smoke Test

- Run 100 steps on identical data order and seed comparing `BF16`, `DelayedScaling`, and `Float8CurrentScaling`.
- Verify: (1) relative train loss gap vs BF16 stays within `< 0.5%` with no divergence in `grad_norm`; (2) fraction of clipped/zeroed FP8 elements remains stable (no sudden spike in `amax` overflow counters); (3) step time actually improves over BF16 (confirm FP8 GEMMs aren't dominated by unfused cast/sync kernels).

## When NOT to Use

- On pre-Hopper hardware (Ampere/Volta) lacking native FP8 Tensor Cores—quantization overhead yields net slowdowns.
- At ultra-long horizons (`> 200B–1T` tokens) on SwiGLU/MoE models without outlier mitigation, where per-tensor dynamic range collapses; prefer `fp8-blockwise-training` on Hopper or `mxfp8-microscaling-pretraining` on Blackwell.
- On tiny models/batch sizes that are HBM-bandwidth-bound on small matrices where FP8 cast kernels exceed GEMM savings.
