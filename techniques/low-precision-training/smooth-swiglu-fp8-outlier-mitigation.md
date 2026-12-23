---
id: smooth-swiglu-fp8-outlier-mitigation
name: "Smooth-SwiGLU & Trillion-Token FP8 Outlier Mitigation"
hardware_backends: [cuda-hopper-blackwell]
category: low-precision-training
modalities:
  - text
  - multimodal
era: 2024
summary: "Prevents late-stage FP8 divergence that emerges after hundreds of billions to trillions of tokens by applying channel-wise Smooth-SwiGLU scaling to suppress correlated weight-alignment outlier spikes inside SwiGLU FFNs, alongside careful handling of Adam second-moment FP8 sensitivity."
optimizes:
  - stability
  - systems-throughput
evidence_tier: T2_single_ablation
aliases:
  - Smooth-SwiGLU
  - Trillion-Token FP8 Stability
  - FP8 SwiGLU Outlier Mitigation
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: regime-dependent
trades_off:
  - compute-efficiency
blast_radius: local-module
symptoms_addressed:
  - fp8-fp4-underflow-nan
  - loss-spike
  - grad-norm-explosion
edges:
  requires:
    - swiglu-and-gated-ffns
  synergizes_with:
    - mxfp8-microscaling-pretraining
    - coat-fp8-optimizer-activation-compression
    - qk-norm
  conflicts_with: []
  evolved_from:
    - fp8-delayed-vs-current-scaling-recipes
observations:
  - source_label: "Fishman et al. (Scaling FP8 training to trillion-token LLMs)"
    date: "2024-09"
    scale:
      params_total: "7B"
      tokens: "2T"
      precision: "FP8 (weights/acts + Adam moments)"
      hardware: "256x Intel Gaudi2"
    outcome: positive
    metric: "loss_parity_and_throughput_vs_bf16"
    delta: "Enabled 7B FP8 pre-training to 2T tokens matching BF16 with ~34% higher throughput after fixing late-stage SwiGLU divergence"
    notes: "Showed that FP8 runs can look healthy for the first 50B-100B tokens before diverging around 200B-1T+ tokens due to SwiGLU weight alignment amplifying activation outliers. Also demonstrated higher FP8 sensitivity in Adam's second moment (v_t) than first moment (m_t)."
    source_url: "https://arxiv.org/abs/2409.12517"
    locator: "Abstract, SwiGLU Outlier Analysis & 2T-token 7B Experiments"
assumptions:
  relies_on:
    - "Gated linear unit FFNs (SwiGLU/GEGLU) where two correlated projections multiply elementwise before the down-projection"
    - "FP8 activation quantization (especially coarse per-tensor delayed scaling, though beneficial under long-horizon fine-grained scaling too)"
  why_it_stalled: "Can be masked on short (< 100B token) ablations, causing teams to skip it until late-stage frontier crashes; partially mitigated (though not always fully eliminated) by fine-grained block-32 MXFP8 or blockwise 1x128 FP8 scaling."
sources:
  - title: "Scaling FP8 training to trillion-token LLMs"
    url: "https://arxiv.org/abs/2409.12517"
    kind: paper
---

## Problem & Motivation

One of the most insidious failure modes in FP8 pre-training is **delayed divergence**: a model can match BF16 loss curves cleanly for the first `50B–100B` tokens and then abruptly destabilize past `200B–1T+` tokens. Fishman et al. (Intel/Technion) isolated the mechanism behind this late-stage cliff inside **SwiGLU** feed-forward layers:
- Over long horizons, weights of `W_gate` and `W_up` slowly align along specific channels.
- Because SwiGLU multiplies `SiLU(x W_gate) * (x W_up)` elementwise, aligned outliers grow **quadratically** relative to typical activations, saturating the input to `W_down`.
- When that `W_down` input is quantized to FP8, its extreme channel stretches the dynamic range across the whole tensor (or large block), collapsing normal activation precision and triggering runaway gradient spikes.

In parallel, the study revealed that when compressing optimizer states to FP8, Adam's **second-order moment `v_t`** is substantially more sensitive to quantization error than the first-order moment `m_t`, because tiny denominator errors skew step sizes globally.

## Mechanism & Clean-Room Architecture

**Smooth-SwiGLU** borrows the exact algebraic invariance idea of SmoothQuant and inserts a channel-wise smoothing factor `s` right before the FP8-quantized down-projection (equivalently dividing the SwiGLU output channels by `s` and multiplying `W_down`'s corresponding input rows by `s`). Because `(h / s) @ (diag(s) @ W_down) == h @ W_down`, the forward function is mathematically unchanged in full precision—while the dynamic range of the activation entering the FP8 cast is dramatically flattened.

In practice, `s` is computed as the per-channel absolute maximum of the SwiGLU intermediate activation (e.g., `s = amax(|h|, dim=tokens)^alpha`, or `s_j = max(|h_{:,j}|)` scaled relative to weights) and updated cleanly so the FP8 quantization of `h` no longer clips or collapses normal channels. The inverse scaling can be folded into the `W_down` FP8 quantization step (or applied dynamically to `W_down` inputs/outputs in the backward pass).

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SmoothSwiGLU(nn.Module):
    """Clean-room illustration of Smooth-SwiGLU before an FP8 down-projection."""
    def __init__(self, d_model: int, d_ff: int, alpha: float = 0.5, eps: float = 1e-6):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.alpha = alpha
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.w_gate(x)) * self.w_up(x)  # [B, T, d_ff]
        # Per-channel smooth scale factor balancing activation vs W_down outlier range
        with torch.no_grad():
            act_max = h.detach().abs().amax(dim=(0, 1)).clamp(min=self.eps)
            w_max = self.w_down.weight.detach().abs().amax(dim=0).clamp(min=self.eps)
            s = (act_max.pow(self.alpha) / w_max.pow(1.0 - self.alpha)).clamp(min=1e-4, max=1e4)
        # In FP8 execution, h_smooth enters the FP8 activation cast and w_smooth enters W_down cast
        h_smooth = h / s
        w_smooth = self.w_down.weight * s.unsqueeze(0)
        return F.linear(h_smooth, w_smooth)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Short ablations give false green lights**: Do *not* conclude an FP8 recipe is safe because it matches BF16 at 10B or 50B tokens. Monitor **SwiGLU intermediate kurtosis / max-to-RMS ratio** from step 0—it grows monotonically long before the loss spikes.
- **Keep `s` detached (`no_grad`)**: Letting gradients flow through `act_max` / `w_max` introduces discontinuous max-element gradients and breaks exact functional equivalence of the smoothing rescaler.
- **Synchronize `act_max` or beware micro-batch bias**: In distributed DP/TP runs, per-micro-batch channel maxes can differ across ranks if `s` isn't reduced (or updated via EMA); un-synchronized smoothing shifts the effective quantization grid across shards.
- **Fusing `s` to protect throughput**: Calling `w_down.weight * s` inside every forward pass copies the entire weight matrix in HBM. In production, fold `s` directly into the FP8 weight-cast kernel (and apply `1 / s` inside the SwiGLU backward/forward epilogue kernel).
- **Adam `v_t` caveat**: If pairing with FP8 optimizer states, avoid naive `E4M3` compression of `v_t`—keep `v_t` in higher precision (BF16/FP32) or use fine-grained/DRE scaling (`coat-fp8-optimizer-activation-compression`).

## Knobs & Hyperparameters

| Knob | Typical Default | Safe Range / Notes |
|---|---|---|
| `smooth_alpha` | `0.5` | `0.5` splits range equally between `h` and `W_down`; raise toward `0.75` if activations dominate outliers |
| `s_clamp` | `[1e-4, 1e4]` | Prevents extreme division/overflow on dead or uninitialized channels |
| `update_cadence` | Per-step or EMA | Track `act_max` in FP32 to avoid FP8/BF16 underflow in the scale itself |
| `adam_v_precision` | `BF16` or `FP32` | Avoid naive FP8 `v_t` on trillion-token runs |

## 100-Step Smoke Test

- Log per-layer `h.abs().amax() / h.pow(2).mean().sqrt()` (crest factor) before and after `SmoothSwiGLU` on your largest MLP layers; confirm crest factor drops sharply while forward outputs match vanilla SwiGLU to BF16/FP32 numerical tolerance (`< 1e-4` relative error in FP32).
- Verify backward gradient parity (`dL/dW_down`, `dL/dW_gate`, `dL/dW_up`) matches vanilla SwiGLU on a fixed batch before enabling FP8 casts.

## When NOT to Use

- On non-gated FFNs (e.g., standard GELU or `relu-squared-activation` MLPs), which lack the multiplicative `gate * up` quadratic outlier amplification mechanism.
- On short compute budgets (`< 20B` tokens) or pure BF16/FP32 runs where dynamic range saturation never occurs—extra smoothing reductions add unnecessary complexity.
- Note: if already using `mxfp8-microscaling-pretraining` (block-32 scales) or `fp8-blockwise-training`, measure crest factors first to verify whether Smooth-SwiGLU adds marginal stability beyond fine-grained scaling.
