---
id: soft-mtp-kl-gradient-recovery
name: "Soft-MTP (KL Gradient Recovery for Multi-Token Prediction)"
category: objectives-losses
modalities:
  - text
era: 2026
summary: "Replaces the noisy residual inside standard Multi-Token Prediction (MTP) cross-entropy gradients with pure KL self-distillation toward the model's own next-token prediction (NTP) distribution via straight-through gradient routing on a shared output head, adding zero parameters and remaining compatible with fused cross-entropy kernels."
optimizes:
  - sample-efficiency
  - downstream-inference
  - stability
evidence_tier: T2_single_ablation
aliases:
  - Soft-MTP
  - KL Gradient Recovery
secondary_categories: []
scale_regimes:
  - tiny-speedrun
  - small-mid
scaling_verdict: untested-at-scale
trades_off: []
step_overhead: moderate
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires:
    - multi-token-prediction
  synergizes_with:
    - fused-transformer-block-kernels-liger
  conflicts_with: []
  evolved_from:
    - multi-token-prediction
observations:
  - source_label: "Multi-Token Prediction Done Right (Teoh, 2026)"
    date: "2026-11"
    scale:
      params_total: "167M-1.2B"
      precision: "bf16"
    outcome: positive
    metric: "ntp_ppl_spec_decoding_and_zero_shot"
    delta: "Improved over standard MTP across 167M-1.2B with lower NTP perplexity, faster speculative decoding, and higher zero-shot accuracy at every scale; lower MTP perplexity from 689M onward; stronger math and code reasoning after fine-tuning at 1.2B"
    notes: "Matches or exceeds direct KL divergence minimization on most metrics without materializing vocab-sized logit matrices; works with both DeepSeek-style and Meta-style MTP."
    source_url: "https://arxiv.org/abs/2610.38331"
    locator: "Abstract, v2 (submitted 2026-10-28, revised 2026-11-23)"
assumptions:
  relies_on:
    - "The MTP and NTP prediction heads share the same linear output projection matrix (lm_head) so KL gradients cancel via linear-head sharing."
    - "The model's NTP distribution serves as a higher-SNR target than one-hot future token labels for multi-token auxiliary gradients."
  why_it_stalled: "Published late 2026; controlled verification at 7B-100B+ frontier pre-training scale remains open."
sources:
  - title: "Multi-Token Prediction Done Right"
    url: "https://arxiv.org/abs/2610.38331"
    kind: paper
---

## Mechanism

Standard Multi-Token Prediction (MTP) applies cross-entropy loss between an auxiliary future-token head $p_{\text{mtp}} = \text{softmax}(W h_{\text{mtp}})$ and the one-hot target token $y_{t+k}$. Decomposing this gradient with respect to the shared output projection reveals two distinct components:

1. **A KL self-distillation term** pulling the MTP head's predictive distribution toward the model's own next-token prediction (NTP) distribution $p_{\text{ntp}}$ for that future position. This term carries strong dark-knowledge signal and directly improves draft-model acceptance during speculative decoding.
2. **A low-SNR interfering residual** arising from the mismatch between the one-hot label and the NTP teacher distribution. As model scale grows, this noisy residual increasingly interferes with both NTP and MTP representation learning.

**Soft-MTP** exploits the **KL gradient-recovery trick**: when the NTP and MTP heads share a linear output matrix $W$, the exact gradient of $\text{KL}(p_{\text{ntp}} \Vert p_{\text{mtp}})$ with respect to the hidden state and shared head parameters equals the difference of their cross-entropy gradients against the same target (or can be routed directly using straight-through estimation on the logits/CE term):

$$
\left.\nabla_{z} \mathcal{L}_{\text{CE}}(z, y)\right|_{z = z_{\text{mtp}}} - \text{sg}\!\left(\left.\nabla_{z} \mathcal{L}_{\text{CE}}(z, y)\right|_{z = z_{\text{ntp}}}\right) = (p_{\text{mtp}} - e_y) - (p_{\text{ntp}} - e_y) = p_{\text{mtp}} - p_{\text{ntp}} = \nabla_{z_{\text{mtp}}} \text{KL}(p_{\text{ntp}} \Vert p_{\text{mtp}})
$$

Because it only combines the already-computed fused cross-entropy backward signals via straight-through routing, Soft-MTP requires **no full vocabulary-sized probability tensors**, works inside fused cross-entropy kernels, supports both DeepSeek-style sequential MTP modules and Meta-style parallel MTP heads, adds zero parameters, and introduces no measurable wall-clock overhead.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn.functional as F

def soft_mtp_loss_shared_head(
    h_ntp: torch.Tensor,      # [N, D] final hidden state predicting token t+k
    h_mtp: torch.Tensor,      # [N, D] MTP head hidden state predicting token t+k
    targets: torch.Tensor,    # [N] target token ids at position t+k
    lm_head_weight: torch.Tensor,  # [V, D] shared linear projection
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clean-room demonstration of the KL gradient-recovery identity.

    With a shared linear head W, d(CE(Wh, y))/d(Wh) = softmax(Wh) - e_y.
    Subtracting the stop-grad NTP gradient eliminates the one-hot term e_y,
    recovering softmax(Wh_mtp) - softmax(Wh_ntp) = d(KL(p_ntp || p_mtp))/d(Wh_mtp)
    without ever forming softmax tensors explicitly inside a fused CE kernel.
    """
    logits_ntp = F.linear(h_ntp.detach(), lm_head_weight.detach())
    logits_mtp = F.linear(h_mtp, lm_head_weight)

    # In production, call a fused chunked CE kernel on both tensors so [N, V]
    # is never materialized in HBM, returning scalar losses (or per-token gradients).
    ce_mtp = F.cross_entropy(logits_mtp, targets)
    # Straight-through surrogate producing exact grad (p_mtp - p_ntp) on logits_mtp:
    with torch.no_grad():
        g_mtp = F.softmax(logits_mtp.float(), dim=-1)
        g_ntp = F.softmax(logits_ntp.float(), dim=-1)
        # Difference of CE grads cancels the one-hot target e_y exactly:
        # (p_mtp - e_y) - (p_ntp - e_y) = p_mtp - p_ntp
        kl_grad_logits = (g_mtp - g_ntp).to(logits_mtp.dtype)
    return (logits_mtp * kl_grad_logits).sum(dim=-1).mean(), ce_mtp.detach()
```

## Hyperparameter Knobs & Safe Defaults

- **MTP loss weight (`lambda_mtp`):** Keep existing standard MTP weighting (typically `0.1–0.3` at small-mid scale) as an initial baseline before tuning upward, since removing the noisy residual raises gradient SNR.
- **Head architecture:** Compatible with both DeepSeek-style chained MTP modules and Meta-style parallel output heads, provided they share `lm_head` weights.
- **Kernel integration:** Route straight-through gradient cancellation inside the fused cross-entropy backward pass so peak HBM stays identical to standard MTP.

## 100-Step Smoke Test

- On a tiny batch (`N = 8, V = 64, D = 32`), verify that the gradient of Soft-MTP with respect to `h_mtp` matches `torch.autograd.grad(F.kl_div(log_p_mtp, p_ntp, reduction='batchmean'), h_mtp)` within `1e-5` (FP32) while requiring no explicit `log_softmax` tensor when fused.
- Confirm that MTP-head stop-gradient stops noisy auxiliary gradients from corrupting the detached NTP teacher target while improving NTP validation perplexity and speculative-decoding acceptance rate over standard one-hot MTP.

## Tradeoffs, Failure Modes & Scale Behavior

- **Untied head requirement:** The exact one-hot cancellation relies on the MTP and NTP distributions sharing the same linear `lm_head` matrix; separate untied heads break the algebraic cancellation.
- **Cold-start teacher quality:** Very early in training, `p_ntp` is near-uniform, though standard NTP CE already dominates early optimization; gains compound as `p_ntp` sharpens and as scale increases (`689M–1.2B` showed clear MTP perplexity gains in addition to NTP gains).
- **Frontier scale check:** Evidence currently covers `167M–1.2B` parameters; controlled ablations at `7B–100B+` frontier MoE scale remain pending.
