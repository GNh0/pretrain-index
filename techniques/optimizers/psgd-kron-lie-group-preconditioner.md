---
id: psgd-kron-lie-group-preconditioner
name: "PSGD & Kron (Lie-Group Kronecker-Factored Preconditioned SGD)"
category: optimizers
modalities:
  - modality-agnostic
era: 2015
summary: "Fits a positive-definite Hessian/whitening preconditioner `P = Q^T Q` online via inverse-free Lie-group updates matching preconditioned gradient perturbations to parameter perturbations; the Kronecker-factored `Kron` variant delivers scalable matrix preconditioning without matrix inversions or Adam's `v` state."
optimizes:
  - compute-efficiency
  - sample-efficiency
  - stability
evidence_tier: T2_single_ablation
aliases:
  - PSGD
  - Preconditioned SGD
  - PSGD Kron
  - Lie-Group Preconditioner
secondary_categories:
  - training-stability
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - systems-throughput
step_overhead: high-unless-fused
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
  - late-stage-plateau
edges:
  requires: []
  synergizes_with:
    - cosine-lr-schedule
    - wsd-schedule
  conflicts_with: []
  evolved_from:
    - sgd-momentum-and-nesterov
observations:
  - source_label: "Preconditioned Stochastic Gradient Descent (Li, 2015)"
    date: "2015-12"
    scale:
      params_total: "classic non-convex / RNN / vision benchmarks"
    outcome: positive
    metric: "convergence_speed_vs_sgd_adam"
    delta: "Introduced inverse-free Lie-group preconditioner fitting directly targeting Hessian/curvature whitening under stochastic noise and non-convexity"
    notes: "Unlike K-FAC/Shampoo, updates the square-root factor `Q` directly without explicit eigendecomposition or matrix inversion."
    source_url: "https://arxiv.org/abs/1512.04202"
    locator: "Abstract, Section 2-4"
  - source_label: "kron_torch / psgd_torch LLM pretraining implementations"
    date: "2024"
    scale:
      params_total: "124M-1.5B"
      precision: "bf16"
    outcome: positive
    metric: "val_loss_efficiency_vs_adamw"
    delta: "Kronecker-factored `Kron` matched or outperformed AdamW and competed closely with Shampoo/SOAP using triangular/diagonal Kronecker factors updated probabilistically"
    notes: "Requires careful tuning of preconditioner update probability and damping; distributed sharding is heavier than AdamW."
    source_url: "https://github.com/evanatyourservice/kron_torch"
    locator: "README & benchmarks"
assumptions:
  relies_on:
    - "Kronecker factorization `Q = Q_L ⊗ Q_R` approximates the inverse-Hessian square root of 2D weight layers accurately."
    - "Preconditioner update cost is amortized via stochastic update probability `p_upd` (e.g., `0.1`)."
  why_it_stalled: "Sharding dense Kronecker factors across FSDP/TP ranks adds communication and memory complexity compared to elementwise AdamW or row-shrunk Dion2; plus exact tuning of `preconditioner_update_probability` and numerical damping takes experience."
sources:
  - title: "Preconditioned Stochastic Gradient Descent (PSGD)"
    url: "https://arxiv.org/abs/1512.04202"
    kind: paper
  - title: "psgd_torch Reference Repository"
    url: "https://github.com/lixilinx/psgd_torch"
    kind: repository
  - title: "kron_torch (Modern LLM PSGD-Kron Implementation)"
    url: "https://github.com/evanatyourservice/kron_torch"
    kind: repository
---

## Problem & Motivation

Matrix preconditioners like `shampoo-and-soap-preconditioning` dramatically improve optimization conditioning compared to diagonal AdamW, but traditionally rely on periodic matrix inversions or eigendecompositions (SVD/Eigh/Cholesky) which are expensive, sensitive to precision loss, and fragile in non-convex landscapes. **PSGD (Preconditioned SGD)** — specifically its **Kronecker-factored `Kron` variant** — avoids matrix inversion altogether by fitting the square-root preconditioner factor $Q$ ($P = Q^T Q$) directly on the Lie group using a tiny stochastic fitting loss.

## Mechanism & Clean-Room Architecture

PSGD minimizes the whitening/curvature-matching criterion over random Gaussian probe pairs $(v, h)$ (where $v$ is a parameter perturbation and $h = Hv \approx \delta g$ is the corresponding gradient perturbation, or damped noisy gradient $g$ in the stochastic whitening form):

$$
\min_{P \succ 0}\; \mathbb{E}\!\left[ \text{tr}(P\, g g^T) + \text{tr}(P^{-1}) \right] \quad \text{parameterized as } P = Q^T Q
$$

With the **Lie-group update**, $Q$ is updated via a left-multiplicative tangent step $Q \leftarrow Q - \eta_Q (\nabla_Q\, Q)$ that stays strictly invertible and preserves positive-definiteness (and upper-triangular structure when projected via `torch.triu`) without ever computing `inv()` or `eigh()`.

For a 2D weight gradient $G \in \mathbb{R}^{m \times n}$, **PSGD-Kron** stores two small factors $Q_L \in \mathbb{R}^{m \times m}$ and $Q_R \in \mathbb{R}^{n \times n}$ (or triangular/diagonal variants when $m$ or $n$ is huge, e.g., vocabulary embeddings), so the preconditioned update is simply:

$$
U = Q_L^T \big(Q_L\, M\, Q_R^T\big) Q_R
$$

```python
import torch

@torch.no_grad()
def psgd_kron_precond_grad(Q_L: torch.Tensor, Q_R: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    """Applies factored preconditioner P = Q^T Q to momentum/gradient G [m, n]."""
    # Equivalent to (Q_L^T Q_L) @ G @ (Q_R^T Q_R) without forming [mn, mn] matrix
    return Q_L.T @ (Q_L @ G @ Q_R.T) @ Q_R

@torch.no_grad()
def psgd_kron_update_factors_sketch(
    Q_L: torch.Tensor, Q_R: torch.Tensor, G: torch.Tensor,
    precond_lr: float = 0.05, damping: float = 1e-6,
):
    """Whitening-form Lie-group step sketch (Q_L, Q_R both upper triangular; see lixilinx/psgd_torch or kron_torch)."""
    V = torch.randn_like(G)
    # In PSGD whitening, (A, B) compare preconditioned gradient norm vs dual inverse probe
    A = Q_L @ (G + damping * V) @ Q_R.T
    # Both Q_L and Q_R are upper triangular, so Q_L.T and Q_R.T are lower triangular (upper=False)
    B = torch.linalg.solve_triangular(
        Q_L.T,
        torch.linalg.solve_triangular(Q_R.T, V.T, upper=False).T,
        upper=False,
    )

    # Lie-group symmetric gradients projected to upper triangle to preserve triangular invariant
    grad_L = (A @ A.T - B @ B.T) / G.shape[1]
    grad_R = (A.T @ A - B.T @ B) / G.shape[0]
    step_L = precond_lr / (grad_L.abs().max().clamp_min(1e-8))
    step_R = precond_lr / (grad_R.abs().max().clamp_min(1e-8))
    Q_L.sub_(step_L * (torch.triu(grad_L) @ Q_L))
    Q_R.sub_(step_R * (torch.triu(grad_R) @ Q_R))
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Vocabulary/embedding matrix blowup:** Storing a full dense `[V, V]` factor `Q_L` for a `128K`-token embedding matrix takes `64 GB`! Production `kron_torch` automatically switches any dimension exceeding `max_size_triangular` (e.g., `4096`–`10000`) to a **diagonal** vector factor.
- **Amortized stochastic updates:** Updating `Q_L, Q_R` on every single step adds unnecessary matmul/triangular-solve overhead. Updating with probability `p_upd = 0.1` (or annealed from `1.0 -> 0.03` early-to-late) gives nearly identical loss curves at a fraction of the compute.
- **BF16 instability in `Q_L, Q_R`:** Preconditioner factors accumulate multiplicative products and triangular solves — keep `Q_L, Q_R` in **FP32** (never BF16!) and guard step size `precond_lr` strictly so factors never lose conditioning.
- **Scale nuance:** Compare `psgd-kron` cleanly against both `shampoo-and-soap-preconditioning` and `muon-optimizer` at your actual hardware/FSDP topology — Kron excels when single-node or replicated matmul FLOPs are cheap relative to memory traffic, while distributed sharding takes custom engineering.

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `precond_update_prob` | `0.1` (or annealed `1.0 -> 0.03`) | `0.02 – 1.0` | Directly controls optimizer wall-clock overhead vs preconditioner freshness. |
| `precond_lr` | `0.05 – 0.1` (annealed late) | `0.01 – 0.2` | Too high causes factor oscillation; anneal during cooldown. |
| `max_size_triangular` | `4096` (fall back to diagonal above) | `2048 – 16384` | Prevents OOM on embeddings, LM heads, and wide MoE gates. |
| `momentum` (`beta1`) | `0.9` | `0.9 – 0.95` | Standard momentum EMA applied before `Q_L^T Q_L M Q_R^T Q_R`. |

## 100-Step Smoke Test

1. Confirm `torch.isfinite(Q_L).all()` and `torch.isfinite(Q_R).all()`, and monitor diagonal min/max ratio (condition number proxy) — spikes above `1e6` signal `precond_lr` is too high or damping is too small.
2. Verify any dimension `> max_size_triangular` (e.g., `wte`, `lm_head`) instantiated a **1D diagonal vector**, not a massive 2D `[V, V]` matrix.
3. Log average step time with `p_upd=0.1` vs `AdamW` baseline to verify overhead stays acceptable for your batch size.

## When NOT to Use

- Do **not** drop dense `Kron` naively onto FSDP/ZeRO-3 `70B+` training without distributed factor-sharding support — use `dion-and-dion2-distributed-orthonormalized` or `muon-optimizer` instead.
- Avoid on tiny batch sizes (`batch_tokens < 16K`) where step time is completely dominated by optimizer kernel launches rather than forward/backward GEMMs.
