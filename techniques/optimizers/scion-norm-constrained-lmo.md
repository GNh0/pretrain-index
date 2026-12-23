---
id: scion-norm-constrained-lmo
name: "Scion (Stochastic Conditional Gradient with Norm-Constrained LMOs)"
category: optimizers
modalities:
  - modality-agnostic
era: 2025
summary: "Formulates neural network training as Frank-Wolfe / stochastic conditional gradient descent using layer-matched Linear Minimization Oracles (LMOs) over operator/spectral/infinity norm balls, eliminating Adam's second-moment buffer and enabling zero-shot hyperparameter transfer across widths and depths."
optimizes:
  - stability
  - sample-efficiency
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - Scion
  - Stochastic Conditional Gradient LMO
  - Norm-Constrained Training
secondary_categories:
  - initialization-parametrization
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off: []
step_overhead: high-unless-fused
blast_radius: optimizer-loop
symptoms_addressed:
  - hp-transfer-failure
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - mup-and-completep
    - muon-rms-matching-and-split-qkv
  conflicts_with: []
  evolved_from:
    - muon-optimizer
observations:
  - source_label: "Training Deep Learning Models with Norm-Constrained LMOs (Pethick et al., 2025)"
    date: "2025-02"
    scale:
      params_total: "nanoGPT (124M-1.3B) & CIFAR/ViT"
      precision: "bf16"
    outcome: positive
    metric: "hp_transfer_and_val_loss_vs_adamw"
    delta: "Matched or outperformed AdamW and Muon across widths/depths with zero-shot LR transfer and only one momentum buffer per parameter (no Adam second moment `v`)"
    notes: "Unifies SignSGD, Spectral/Muon, and normalized SGD under a principled Frank-Wolfe / LMO framework matched to layer input/output geometries."
    source_url: "https://arxiv.org/abs/2502.07529"
    locator: "Abstract, Section 2-4"
  - source_label: "Fantastic Pretraining Optimizers and Where to Find Them (Wen et al., 2025)"
    date: "2025-09"
    scale:
      params_total: "0.1B-1.2B"
      tokens: "1x-8x Chinchilla"
    outcome: mixed
    metric: "speedup_vs_tuned_adamw_across_scale"
    delta: "Confirmed matrix-based LMO optimizers outperform scalar methods, but their relative speedup over well-tuned AdamW shrinks from ~1.4x at 0.1B toward ~1.1x at 1.2B"
    notes: "Evaluated cleanly post-cooldown across 1x-8x Chinchilla token ratios."
    source_url: "https://arxiv.org/abs/2509.02046"
    locator: "Abstract & Scale Comparison"
assumptions:
  relies_on:
    - "Each layer type receives a geometry-matched norm ball (spectral/RMS->RMS for hidden linear layers, row/col max or sign for embeddings/head)."
    - "Weight constraints are enforced via convex combination `(1 - gamma_t) * W + gamma_t * LMO(M)` (uncoupled Frank-Wolfe) rather than naive unconstrained steps."
  why_it_stalled: "Sensitivity to picking the exact right LMO radius `gamma` / layer norm mapping across diverse modern architectures (MoE routers, gated norms, embeddings), and diminishing speedups over tuned AdamW at `1B+` scale (`2509.02046`)."
sources:
  - title: "Training Deep Learning Models with Norm-Constrained LMOs (Scion)"
    url: "https://arxiv.org/abs/2502.07529"
    kind: paper
  - title: "Fantastic Pretraining Optimizers and Where to Find Them"
    url: "https://arxiv.org/abs/2509.02046"
    kind: paper
---

## Problem & Motivation

Standard optimizers treat embeddings, hidden 2D weight matrices, and output logits uniformly, relying on AdamW's second moment $v_t$ to adapt element-wise step sizes — yet they still require delicate width/depth retuning (`mup-and-completep`). Meanwhile, `muon-optimizer` applies spectral orthogonalization to hidden layers without explicitly bounding total parameter norm growth (leading to unbounded weight drift unless decoupled WD is added manually).

**Scion** unifies these ideas under **stochastic conditional gradient (Frank-Wolfe)**: every parameter group is constrained to a norm ball matched to its layer's mathematical role (spectral, row-RMS, or $\ell_\infty$), giving **automatic norm control, zero second-moment memory, and strong zero-shot LR transfer**.

## Mechanism & Clean-Room Architecture

Given momentum buffer $M_t = (1 - \alpha) M_{t-1} + \alpha G_t$ and step size $\eta_t$:

$$
\Delta_t = \mathrm{LMO}_{\|\cdot\|}(M_t) = \arg\min_{\|D\| \le r} \langle M_t, D \rangle
$$

$$
W_{t+1} = (1 - \eta_t) W_t + \eta_t \Delta_t \quad \text{(constrained Scion)}
$$

Equivalently, setting $W_{t+1} = W_t + \eta_t \Delta_t$ gives unconstrained LMO / Scion-unconstrained, recovering Muon + SignSGD without the implicit weight-decay term.

Layer-specific Linear Minimization Oracles (LMOs):
- **Hidden 2D linear layers (`RMS -> RMS` spectral ball):** $\Delta = -r \cdot \sqrt{d_{\text{out}} / d_{\text{in}}} \cdot \text{orth}(M)$ via Newton-Schulz iterations (same core primitive as Muon!).
- **Input embedding / output `lm_head`:** Sign/row-normalized or `max`/`l1`-to-`RMS` LMO so individual token rows maintain bounded output logit magnitudes.

```python
import torch

@torch.no_grad()
def scion_hidden_step(
    W: torch.Tensor,               # [d_out, d_in]
    M: torch.Tensor,               # [d_out, d_in] momentum EMA
    G: torch.Tensor,               # [d_out, d_in] gradient
    newton_schulz_fn,              # returns approximate polar factor U V^T
    lr: float = 0.02,
    alpha: float = 0.1,            # momentum smoothing (1 - beta1)
    radius: float = 1.0,           # norm ball radius r
    constrained: bool = True,      # True = Frank-Wolfe convex combination (implicit WD)
):
    M.mul_(1.0 - alpha).add_(G, alpha=alpha)
    d_out, d_in = W.shape
    scale = radius * (d_out / d_in) ** 0.5
    lmo_dir = -newton_schulz_fn(M) * scale
    if constrained:
        # Built-in norm constraint: ||W||_op stays bounded by radius without separate WD!
        W.mul_(1.0 - lr).add_(lmo_dir, alpha=lr)
    else:
        W.add_(lmo_dir, alpha=lr)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Constrained Scion already includes weight decay:** In constrained mode `W <- (1 - lr) W + lr * LMO`, `(1 - lr)` **is** decoupled weight decay tied directly to `lr` and `radius`. Do not stack extra AdamW-style WD on top of constrained Scion unless intentionally shrinking the effective radius.
- **Wrong norm for embeddings / `lm_head`:** Applying hidden spectral Newton-Schulz directly to a huge `[V, D]` embedding matrix collapses rare-token rows and blows up compute. Use column/row-wise RMS or sign LMO for embeddings and LM head.
- **Momentum parameterization difference:** Scion typically writes `M = (1 - alpha) M + alpha G` (with `alpha = 0.1` corresponding to `beta1 = 0.9`). Passing `alpha = 0.9` flips the intended smoothing!
- **Diminishing matrix-optimizer edge at scale (`2509.02046`):** Wen et al. confirm Scion/Muon/SOAP scale better than scalar variants, yet the relative FLOP speedup over carefully tuned AdamW narrows toward `~1.1x` as model size climbs past `1B`.

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `radius` (`r`) | `1.0 – 50.0` (depends on layer norm choice & constrained vs unconstrained) | Tune once per layer type at tiny scale | In constrained Scion, `radius` sets the steady-state operator norm bound of `W`. |
| `lr` (`eta_t`) | Transfers directly across width under RMS->RMS scaling | `1e-3 – 5e-2` (decayed to `0`) | Decaying `lr` to `0` linearly or with cosine matches D2Z/WSD theory. |
| `alpha` | `0.1` (`beta1 = 0.9`) | `0.05 – 0.2` | Smaller `alpha` smooths noisy gradients; pair with no bias correction. |

## 100-Step Smoke Test

1. Monitor operator/Frobenius norms of hidden weights in constrained mode: norms must move monotonically toward `radius * sqrt(...)` and plateau smoothly (never diverge upward).
2. Transfer identical `lr` and `radius` from a `width=256` proxy model to a `width=1024` model for 100 steps: initial loss slope and layer activation RMS should track closely (`<10%` shift).
3. Verify `M` contains finite values and Newton-Schulz inputs never hit zero-norm division.

## When NOT to Use

- Do **not** switch from a well-tuned distributed `muon-optimizer` / `dion-and-dion2-distributed-orthonormalized` stack on FSDP/TP clusters without validating LMO norm assignments for every exotic module (MoE routers, SSM state projections, LayerNorm/RMSNorm scales).
- Avoid when exact compatibility with existing AdamW checkpoint states or standard `torch.optim` fused kernels is required.
