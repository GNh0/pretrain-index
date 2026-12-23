---
id: sgd-momentum-and-nesterov
name: SGD with Polyak & Nesterov Accelerated Momentum
category: optimizers
modalities:
  - modality-agnostic
era: 1983
summary: "Classical first-order accelerated gradient descent (Polyak 1964, Nesterov 1983, Sutskever 2013) that damps oscillations along high-curvature directions via velocity accumulation—historically surpassed by AdamW on Transformers yet revived as the essential outer optimizer in DiLoCo and the inner velocity inside Muon."
optimizes:
  - compute-efficiency
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - SGD Momentum
  - Nesterov Momentum
  - NAG
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - sample-efficiency
step_overhead: low
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - diloco-and-low-comm-training
    - muon-optimizer
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "On the Importance of Initialization and Momentum in Deep Learning (Sutskever et al., ICML 2013)"
    date: "2013-06"
    scale:
      params_total: "Deep RNNs / Feedforward networks"
      precision: "fp32"
    outcome: positive
    metric: "deep_optimization_convergence"
    delta: "Demonstrated Nesterov momentum (mu=0.9-0.99) + careful initialization matched second-order Hessian-Free optimization on deep networks at first-order cost"
    notes: "Became the standard CNN/ResNet optimizer for a decade, but struggled on Transformers due to extreme Hessian block heterogeneity across attention/MLP/embeddings."
    source_url: "https://proceedings.mlr.press/v28/sutskever13.html"
    locator: "Section 3-5, Table 1-2"
  - source_label: "DiLoCo (Douillard et al., 2023) & Muon (Jordan et al., 2024)"
    date: "2024-10"
    scale:
      params_total: "124M -> 10B+ LLMs"
      precision: "bf16"
    outcome: positive
    metric: "modern_revival"
    delta: "Nesterov momentum resurged inside 2024-2026 frontier pre-training as (a) DiLoCo's mandatory outer island optimizer (lr=0.7, mu=0.9) and (b) Muon's pre-orthogonalization Nesterov velocity (mu=0.95)"
    notes: "Classic expired-bottleneck revival: raw SGD-M stalls on un-preconditioned Transformers, but Nesterov velocity paired with spectral orthogonalization (Muon) or inner AdamW (DiLoCo) beats plain AdamW!"
    source_url: "https://arxiv.org/abs/2311.08105"
    locator: "Section 3.2, Table 2"
assumptions:
  relies_on:
    - "Assumes comparable curvature scales across parameter blocks; fails on raw Transformers where embeddings, norms, and QKV have wildly different gradient spectra."
  why_it_stalled: "Raw SGD+Momentum underperformed AdamW severely on Transformers (Zhang et al. 2020 heavy-tailed attention gradient noise), until Muon and DiLoCo rescued Nesterov momentum by pairing it with spectral orthogonalization or inner adaptive preconditioning."
sources:
  - title: "On the importance of initialization and momentum in deep learning"
    url: "https://proceedings.mlr.press/v28/sutskever13.html"
    kind: paper
  - title: "DiLoCo: Distributed Low-Communication Training of Language Models"
    url: "https://arxiv.org/abs/2311.08105"
    kind: paper
---

## Mechanism

Polyak heavy-ball momentum integrates an exponential moving average of gradients `v_t = mu * v_{t-1} + g_t` (`w_t = w_{t-1} - lr * v_t`). **Nesterov Accelerated Gradient (NAG)** evaluates the gradient at the lookahead position (equivalently forming the lookahead update `u_t = g_t + mu * v_t`), adding phase lead that damps overshoot along steep valley walls.

While raw SGD+Momentum fails to match `adamw-decoupled` on standalone Transformers (due to extreme blockwise Hessian disparity between embeddings, attention, and FFNs), Nesterov momentum remains the mathematical engine inside both `muon-optimizer` (orthogonalized Nesterov momentum) and `diloco-and-low-comm-training` (outer pseudo-gradient Nesterov sync).

## Minimal Clean-Room Pseudocode

```python
import torch

@torch.no_grad()
def nesterov_momentum_buffer(g: torch.Tensor, v: torch.Tensor, mu: float = 0.95) -> torch.Tensor:
    # Exact Nesterov lookahead direction used inside Muon and DiLoCo outer updates
    v.mul_(mu).add_(g)
    return g.add(v, alpha=mu)
```

## Hyperparameter Knobs & Safe Defaults

- **Inside Muon:** `mu = 0.95` (warmed up from `0.85 -> 0.95` over the first 300 steps in `modded-nanogpt`!).
- **Inside DiLoCo outer loop:** `outer_mu = 0.9`, `outer_lr = 0.7`.

## 100-Step Smoke Test

- Verify `nesterov=True` outperforms `nesterov=False` inside Muon/DiLoCo ablations by checking smoother step-to-step validation loss variance at high momentum (`0.95`).

## Tradeoffs, Failure Modes & Scale Behavior

- **Do NOT use raw SGD+Momentum on Transformer LLMs** without per-block preconditioning (`adamw-decoupled` or `muon-optimizer`): embeddings and attention blocks will stall by `>0.3` nats behind AdamW.
