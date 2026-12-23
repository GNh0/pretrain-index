---
id: sophia-second-order-hessian
name: "Sophia (Stochastic Clipped Second-Order Diagonal Hessian)"
category: optimizers
modalities:
  - text
  - modality-agnostic
era: 2023
summary: "Maintains an infrequently updated diagonal Hessian estimate (Hutchinson or Gauss-Newton-Bartlett) to precondition momentum with element-wise clipping (`clip(m / max(rho * h, eps), -1, 1)`), targeting heterogeneous curvature across LLM layers with low memory overhead."
optimizes:
  - compute-efficiency
  - sample-efficiency
evidence_tier: T2_single_ablation
aliases:
  - Sophia
  - Sophia-G
  - Sophia-H
secondary_categories:
  - training-stability
scale_regimes:
  - tiny-speedrun
  - small-mid
scaling_verdict: regime-dependent
trades_off:
  - stability
step_overhead: moderate
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - cosine-lr-schedule
  conflicts_with: []
  evolved_from:
    - adamw-decoupled
observations:
  - source_label: "Sophia: A Scalable Stochastic Second-Order Optimizer for LLM Pre-training (Liu et al., 2023)"
    date: "2023-05"
    scale:
      params_total: "125M-1.5B GPT-2 family"
      precision: "bf16"
    outcome: positive
    metric: "steps_and_compute_to_target_val_loss"
    delta: "Reported ~2x speedup over AdamW on GPT-2 125M-1.5B using Gauss-Newton-Bartlett (Sophia-G) diagonal Hessian updates every k=10 steps"
    notes: "Uses element-wise clipping parameter `rho` to guard against non-convexity and stale/noisy Hessian entries."
    source_url: "https://arxiv.org/abs/2305.14342"
    locator: "Abstract, Section 2-4"
  - source_label: "Fantastic Pretraining Optimizers and Where to Find Them (Wen et al., 2025)"
    date: "2025-09"
    scale:
      params_total: "0.1B-1.2B"
      tokens: "1x-8x Chinchilla"
    outcome: mixed
    metric: "fair_tuned_speedup_vs_adamw"
    delta: "Under fair equal-budget hyperparameter sweeps evaluated at full LR cooldown, Sophia showed much smaller advantage (often trailing or matching tuned AdamW) and higher hyperparameter sensitivity"
    notes: "Flagged that early Sophia comparisons transferred AdamW's default LR/beta/WD rather than retuning AdamW fairly."
    source_url: "https://arxiv.org/abs/2509.02046"
    locator: "Abstract & Benchmark Tables"
assumptions:
  relies_on:
    - "Diagonal curvature approximation changes slowly enough that updating `h_t` every `k=10` steps keeps average step cost small."
    - "Per-coordinate Gauss-Newton-Bartlett sampling uses a fresh batch of sampled labels from model logits (not ground-truth labels)."
  why_it_stalled: "High sensitivity to clipping (`rho`), Hessian EMA (`beta2`), and LR sweeps — combined with mixed replication against strongly tuned AdamW and the rise of simpler/stronger matrix-orthogonalizing optimizers (Muon, SOAP, Dion) — limited frontier adoption."
sources:
  - title: "Sophia: A Scalable Stochastic Second-Order Optimizer for Language Model Pre-training"
    url: "https://arxiv.org/abs/2305.14342"
    kind: paper
  - title: "Sophia Official Repository"
    url: "https://github.com/Liuhong99/Sophia"
    kind: repository
  - title: "Fantastic Pretraining Optimizers and Where to Find Them"
    url: "https://arxiv.org/abs/2509.02046"
    kind: paper
---

## Problem & Motivation

First-order adaptive methods like AdamW normalize gradients by the root-mean-square gradient magnitude $\sqrt{v_t}$, which acts as a rough diagonal proxy for gradient variance rather than true loss curvature. In Transformer pretraining, loss curvature varies wildly across coordinates and layers (sharp directions oscillate while flat directions crawl). **Sophia** directly estimates a cheap **diagonal Hessian** preconditioner $h_t$ every $k$ steps and pairs it with **element-wise clipping** so negative/near-zero curvature never causes explosive Newton steps.

## Mechanism & Clean-Room Architecture

At every step $t$:

1. Update momentum EMA: $m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$.
2. Every $k$ steps (typically `k = 10`), estimate the diagonal Hessian $\hat{h}_t$:
   - **Sophia-G (Gauss-Newton-Bartlett, preferred for LLMs):** Sample synthetic labels $\hat{y} \sim p_\theta(\cdot \mid x)$ from the model's current output distribution, compute the gradient $\hat{g}$ of the CE loss w.r.t. $\hat{y}$ on a small sub-batch `B_h`, and set $\hat{h}_t = B_h \cdot \hat{g}^2$ (guaranteed non-negative!).
   - **Sophia-H (Hutchinson):** Use a second-order Hessian-vector product with Rademacher noise $u \in \{\pm 1\}^d$: $\hat{h}_t = u \odot (\nabla^2 \mathcal{L} u)$.
   Update EMA: $h_t = \beta_2 h_{t-1} + (1 - \beta_2) \hat{h}_t$.
3. Apply decoupled weight decay and **clipped diagonal Newton step**:

$$
\theta_{t+1} = \theta_t - \eta_t \lambda \theta_t - \eta_t \cdot \text{clip}\!\left(\frac{m_t}{\max(\rho h_t,\; \epsilon)},\; -1,\; 1\right)
$$

Note: in the paper $\rho$ is written as $\gamma$, with defaults `0.05` for Sophia-G and `0.01` for Sophia-H; the official `Liuhong99/Sophia` implementation uses `rho` in the denominator and omits `m_t` bias correction.

```python
import torch

@torch.no_grad()
def sophia_update_hessian_ema(params, gnb_grads, hess_states, beta2: float = 0.99, hess_bs: int = 256):
    """Call every k steps using gradient g_hat from labels sampled from model's own softmax."""
    for p, g_hat, h in zip(params, gnb_grads, hess_states):
        # Diagonal Gauss-Newton-Bartlett estimator (guaranteed >= 0)
        h.mul_(beta2).addcmul_(g_hat, g_hat, value=(1.0 - beta2) * hess_bs)

@torch.no_grad()
def sophia_step(params, grads, m_states, h_states, lr: float, wd: float, beta1: float = 0.965, rho: float = 0.04, eps: float = 1e-15):
    for p, g, m, h in zip(params, grads, m_states, h_states):
        m.mul_(beta1).add_(g, alpha=1.0 - beta1)
        if wd != 0.0:
            p.mul_(1.0 - lr * wd)
        # Clipped preconditioned update matching arXiv:2305.14342 & Liuhong99/Sophia
        # (rho scales h inside the denominator; omits m bias correction)
        ratio = (m / (rho * h).clamp_min(eps)).clamp_(-1.0, 1.0)
        p.add_(ratio, alpha=-lr)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Using ground-truth labels instead of sampled labels $\hat{y}$:** Passing true labels to `sophia_update_hessian_ema` computes the empirical Fisher (`g^2`, just like Adam!) instead of the Gauss-Newton diagonal Hessian (`E_{\hat{y} \sim p}[g_{\hat{y}}^2]`). Always draw $\hat{y} \sim \text{Categorical}(\text{softmax}(\text{logits}))$.
- **Missing the `hess_bs` factor:** The exact GNB identity is $B_h \cdot \big(\frac{1}{B_h} \sum_i \nabla \ell_i\big)^2$. Forgetting the batch-size multiplier shrinks $h$ by $1/B_h$ and drives `ratio` straight into clipping on 100% of coordinates (degenerating into SignSGD/Lion!).
- **Clipping fraction monitoring:** If `95%+` of entries hit `±1`, Sophia silently degenerates into `lion-sign-momentum` / SignSGD. Healthy Sophia runs typically clip ~`10%–50%` of coordinates depending on phase.
- **Fair-tuning warning (`2509.02046`):** Wen et al. (2025) showed that when AdamW receives the same hyperparameter tuning budget and evaluation is performed strictly post-cooldown, Sophia's 2× headline speedup narrows dramatically or disappears.

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `rho` (Hessian scale / clip threshold) | `0.04` (Sophia-G) | `0.01 – 0.1` | Scales `h` in the denominator (`clip(m / (rho * h), -1, 1)`): *smaller* `rho` yields *larger* unclipped steps and **more** clipping — retune together with `lr`. |
| `k` (Hessian interval) | `10` | `5 – 20` | Larger `k` amortizes the extra sampled-label backward pass; too large makes `h` stale. |
| `beta1`, `beta2` | `0.965`, `0.99` | `beta1: 0.9–0.98`, `beta2: 0.95–0.999` | Note higher `beta1` than AdamW's `0.9`. |
| `wd` | `~2x` AdamW (e.g., `0.2`) | `0.1 – 0.3` | Paired with lower LR vs AdamW (`lr` tuned jointly with `rho`). |

## 100-Step Smoke Test

1. Verify `h.min() >= 0.0` (GNB) and check the **clipped coordinate fraction** `mean(|ratio| >= 1.0)`: expect roughly `0.1 – 0.6` (if `>0.98` or `<0.01`, `hess_bs` scaling or `rho` is wrong!).
2. Confirm the extra backward pass for $\hat{y}$ happens only when `step % k == 0` so average step time overhead stays `< ~10%`.
3. Compare step 100 loss directly against an equally tuned `adamw-decoupled` run before committing compute.

## When NOT to Use

- Do **not** use Sophia on large distributed clusters (`10B+`) without first verifying it beats a fairly tuned AdamW **or** `muon-optimizer` / `shampoo-and-soap-preconditioning` at end-of-cooldown (`2509.02046`).
- Avoid if custom FSDP/pipeline hooks make an extra non-standard backward pass with sampled labels brittle or slow.
