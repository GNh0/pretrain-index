---
id: lars-and-lamb-layerwise-adaptive
name: "LARS & LAMB (Large-Batch Layerwise Trust-Ratio Optimizers)"
hardware_backends: [hardware-agnostic, tpu]
category: optimizers
modalities:
  - modality-agnostic
era: 2017
summary: "Stabilizes ultra-large-batch pretraining (e.g., 32K–64K sequences) by scaling each layer's optimizer update by the trust ratio `||w_l|| / ||u_l||` (LARS for SGD+momentum, LAMB for AdamW), keeping relative step sizes balanced across layers."
optimizes:
  - stability
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - LARS
  - LAMB
  - Layer-wise Adaptive Rate Scaling
  - Layer-wise Adaptive Moments optimizer for Batch training
secondary_categories:
  - schedules-batching
scale_regimes:
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - sample-efficiency
step_overhead: moderate
blast_radius: optimizer-loop
symptoms_addressed:
  - loss-spike
  - grad-norm-explosion
edges:
  requires: []
  synergizes_with:
    - critical-batch-size-and-batch-warmup
    - bidirectional-mlm-pretraining
  conflicts_with: []
  evolved_from:
    - sgd-momentum-and-nesterov
observations:
  - source_label: "Large Batch Training of Convolutional Networks (LARS, You et al., 2017)"
    date: "2017-08"
    scale:
      params_total: "ResNet-50 ImageNet"
      batch_tokens: "32K images"
    outcome: positive
    metric: "top1_accuracy_at_32k_batch"
    delta: "Scaled SGD+momentum batch size up to 32K images on ImageNet with no accuracy drop using per-layer trust ratio `eta * ||w|| / ||g + wd * w||`"
    notes: "Enabled fast data-parallel vision pretraining when per-layer gradient-to-weight ratios spanned orders of magnitude."
    source_url: "https://arxiv.org/abs/1708.03888"
    locator: "Section 3-4, Table 1-3"
  - source_label: "Large Batch Optimization for Deep Learning: Training BERT in 76 Minutes (LAMB, You et al., ICLR 2020)"
    date: "2019-04"
    scale:
      params_total: "BERT-Large (340M)"
      batch_tokens: "32K-64K sequences"
    outcome: positive
    metric: "time_to_target_BERT_MLM_loss"
    delta: "Cut BERT-Large pretraining wall-clock from ~3 days down to 76 minutes on TPUv3 pods using batch size 65,536 without losing GLUE/SQuAD accuracy"
    notes: "Must exclude bias and LayerNorm gain parameters from trust-ratio scaling and weight decay."
    source_url: "https://arxiv.org/abs/1904.00962"
    locator: "Section 3-5, Table 1-3"
assumptions:
  relies_on:
    - "Batch size is far above standard critical batch size (`>= 10M-50M` tokens/step) where naive AdamW/SGD diverges from mismatched layerwise update-to-weight ratios."
    - "Trust ratio is safely skipped on bias and normalization scale parameters (`||w||` can start at `0` or stay small)."
  why_it_stalled: "Modern autoregressive frontier LLM pretraining operates closer to the `critical-batch-size-and-batch-warmup` frontier (typically 2M–16M tokens) where well-tuned AdamW with QK-Norm, `beta2=0.95`, and LR warmup achieves better sample efficiency and final perplexity than LAMB."
sources:
  - title: "Large Batch Training of Convolutional Networks (LARS)"
    url: "https://arxiv.org/abs/1708.03888"
    kind: paper
  - title: "Large Batch Optimization for Deep Learning: Training BERT in 76 minutes (LAMB)"
    url: "https://arxiv.org/abs/1904.00962"
    kind: paper
---

## Problem & Motivation

When scaling mini-batch size aggressively (e.g., `32K–64K` sequences to saturate thousands of accelerators), practitioners raise the learning rate accordingly — only to hit divergence because the ratio of weight norm to update norm $\|w_l\| / \|u_l\|$ differs by **orders of magnitude** across layers (embeddings vs. early attention projections vs. final classifiers). Layers with small $\|w_l\|$ take massive relative steps and blow up before deep layers barely move.

**LARS** (for SGD+momentum) and **LAMB** (for AdamW) solve this by normalizing every layer's update vector to match its own parameter norm via a **trust ratio** $\phi_l$.

## Mechanism & Clean-Room Architecture

For each eligible tensor (layer) $l$ with weights $w_l$ and base optimizer update $u_l$ (including decoupled weight decay $\lambda w_l$):

- **AdamW base direction (LAMB):** $u_l = \frac{\hat{m}_l}{\sqrt{\hat{v}_l} + \epsilon} + \lambda w_l$
- **SGD+momentum base direction (LARS):** $u_l = v_l + \lambda w_l$
- **Trust ratio scaling:**

$$
\tau_l = \begin{cases} \mathrm{clip}\!\left(\dfrac{\|w_l\|_2}{\|u_l\|_2},\; 0,\; \tau_{\max}\right) & \text{if } \|w_l\|_2 > 0 \text{ and } \|u_l\|_2 > 0 \\ 1 & \text{otherwise} \end{cases}
$$

$$
w_l \leftarrow w_l - \eta_t \cdot \tau_l \cdot u_l
$$

Notice: every layer moves by a controlled fraction $\approx \eta_t$ of its own Euclidean weight norm per step.

```python
import math
import torch

@torch.no_grad()
def lamb_layer_step(
    param: torch.Tensor,
    grad: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    step: int,
    lr: float,
    wd: float = 0.01,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-6,
    apply_trust_ratio: bool = True,  # False for bias / LayerNorm / RMSNorm!
    trust_clip: float = 10.0,
):
    m.mul_(beta1).add_(grad, alpha=1.0 - beta1)
    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
    bc1 = 1.0 - beta1 ** step
    bc2 = 1.0 - beta2 ** step
    update = (m / bc1) / ((v.sqrt() / math.sqrt(bc2)).add_(eps))
    if wd != 0.0:
        update.add_(param, alpha=wd)

    if apply_trust_ratio:
        w_norm = param.norm(2)
        u_norm = update.norm(2)
        if w_norm > 0 and u_norm > 0:
            trust_ratio = (w_norm / u_norm).clamp(max=trust_clip)
        else:
            trust_ratio = 1.0
    else:
        trust_ratio = 1.0

    param.add_(update, alpha=-lr * trust_ratio)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Zero-initialized biases/projections collapse:** If a layer is initialized to zero (`||w_l|| == 0`, such as zero-init residual projections `W_O`/`W_down` or biases), the trust ratio returns **`0.0`**, permanently freezing that parameter! Always exclude biases, norms, and zero-initialized parameters from trust-ratio scaling (or fall back to `trust_ratio = 1.0` when `w_norm == 0`).
- **Missing `trust_clip` (`10.0`):** Very small gradients or rare updates can produce huge `w_norm / u_norm` ratios when `u_norm` drops near zero, causing sudden layer explosion. Cap `trust_ratio` (commonly `10.0`).
- **Fused/global norm vs. per-matrix norm:** Applying trust ratio across fused `[3*d, d]` QKV matrices couples Q, K, and V norms differently from split tensors — match your architecture consistently.
- **Hidden LR shift vs. AdamW:** Because `trust_ratio` multiplies `lr` directly (often `~10–100x` larger than `1.0` on large matrices!), LAMB/LARS require **much higher nominal learning rates** than AdamW (e.g., `1e-3 – 3e-3` for BERT-Large vs `1e-4`).

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `trust_clip` | `10.0` | `1.0 – 50.0` | Prevents runaway scaling when update norms dip transiently. |
| `exclude_params` | Biases, RMSNorm/LayerNorm, zero-init gates | Mandatory exclusion | Never let `w_norm == 0` freeze a learnable tensor. |
| `lr` (peak) | `~sqrt(B)` scaling rule | `5e-4 – 5e-3` (LAMB) | Do not copy AdamW's LR directly; retune for trust-ratio magnitude. |
| `wd` | `0.01` | `0.0 – 0.1` | Remember WD enters `u_l` *before* trust-ratio normalization in standard LAMB. |

## 100-Step Smoke Test

1. Log `trust_ratio` per layer across steps 1–100: confirm zero trainable layers have `trust_ratio == 0.0` (frozen zero-init bug!) and none sit clamped at `trust_clip` persistently.
2. Check that embeddings, Q/K/V/O, and MLP projections all maintain comparable relative update ratios `||Δw_l|| / ||w_l||`.
3. Verify biases and LayerNorm/RMSNorm parameters bypass trust-ratio scaling and weight decay.

## When NOT to Use

- Do **not** use LAMB/LARS for standard-batch autoregressive LLM pretraining (`<= 4M` tokens/step) — well-tuned `adamw-decoupled` (+ `critical-batch-size-and-batch-warmup`) or `muon-optimizer` almost always reaches strictly lower final validation loss per token.
- Avoid on models using zero-initialized residual projections (`fixup-rezero-and-smallinit`, `adaln-zero`) unless those matrices are explicitly excluded from trust-ratio multiplication.
