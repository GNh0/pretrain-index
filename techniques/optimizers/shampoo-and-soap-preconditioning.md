---
id: shampoo-and-soap-preconditioning
name: Kronecker-Factored Matrix Preconditioning (Shampoo & SOAP)
category: optimizers
modalities:
  - modality-agnostic
era: 2018
summary: "Maintains left and right Kronecker gradient covariance preconditioners L_t, R_t for 2D weight matrices (Shampoo) and runs AdamW directly inside Shampoo's eigenbasis (SOAP), delivering ~35%-40% iteration reduction over AdamW and forming the direct theoretical lineage behind Muon."
optimizes:
  - sample-efficiency
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Shampoo
  - Distributed Shampoo
  - SOAP
  - Kronecker Preconditioning
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - systems-throughput
step_overhead: high-unless-fused
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - adamw-decoupled
    - wsd-schedule
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Shampoo: Preconditioned Stochastic Tensor Optimization (Gupta et al., Google, ICML 2018)"
    date: "2018-02"
    scale:
      params_total: "Transformer / ResNet baselines"
      precision: "fp32"
    outcome: positive
    metric: "steps_to_target_loss"
    delta: "Nearly halved iterations to target perplexity vs Adam/SGD by preconditioning 2D gradients with L_t^(-1/4) G_t R_t^(-1/4)"
    notes: "Historically stalled in widespread LLM use until Distributed Shampoo (2020-2023) amortized matrix root inverses asynchronously across workers."
    source_url: "https://arxiv.org/abs/1802.09568"
    locator: "Section 3-5, Figure 1-2"
  - source_label: "SOAP: Improving and Stabilizing Shampoo using Adam (Vyas et al., Harvard/Stanford, ICLR 2025)"
    date: "2024-09"
    scale:
      params_total: "360M & 660M LLMs"
      precision: "bf16"
    outcome: positive
    metric: "iterations_and_wallclock_vs_adamw"
    delta: "Reduced iterations by >40% and wall-clock time by >35% vs tuned AdamW (and ~20% vs Shampoo) by running AdamW inside Shampoo's periodically updated eigenbasis Q_L, Q_R"
    notes: "Showed Shampoo with momentum is mathematically equivalent to Adafactor in Shampoo's eigenbasis; upgrading to full AdamW in that basis eliminates Shampoo's brittle grafting and root-inverse sensitivity!"
    source_url: "https://arxiv.org/abs/2409.11321"
    locator: "Section 2-4, Figure 1-3, Table 1"
assumptions:
  relies_on:
    - "Amortized eigendecomposition frequency (every 10-50 steps) assumes curvature eigenspaces evolve slowly across steps."
  why_it_stalled: "Shampoo's O(d^3) matrix root inverse and extra L_t/R_t HBM state made it expensive at 100B+ scale compared to Muon's stateless 5-step BF16 Newton-Schulz orthogonalization."
sources:
  - title: "SOAP: Improving and Stabilizing Shampoo using Adam"
    url: "https://arxiv.org/abs/2409.11321"
    kind: paper
  - title: "Shampoo: Preconditioned Stochastic Tensor Optimization"
    url: "https://arxiv.org/abs/1802.09568"
    kind: paper
---

## Mechanism

AdamW preconditions each matrix entry independently (diagonal curvature), ignoring strong row/column correlations in 2D Transformer weights. **Shampoo** tracks two much smaller covariance matrices `L_t = EMA(G G^T) ∈ R^{m×m}` and `R_t = EMA(G^T G) ∈ R^{n×n}` and preconditions via `L_t^(-1/4) G_t R_t^(-1/4)`.

**SOAP** improves and stabilizes Shampoo with a clean insight:
1. Maintain orthogonal eigenbases `Q_L, Q_R` of `L_t, R_t` (updated via cheap periodic QR/power-iteration every `f = 10–50` steps, avoiding unstable matrix `-1/4` roots!).
2. Rotate the raw gradient into the eigenbasis: `G' = Q_L^T G Q_R`.
3. Run standard **AdamW** (first and second moments `m', v'`) inside that rotated basis to get `U'`.
4. Rotate the update back to parameter space: `U = Q_L U' Q_R^T` and apply decoupled weight decay!

*(Note: Setting Shampoo's EMA decay to `0` on the current momentum matrix directly recovers `muon-optimizer`—polar orthogonalization `(G G^T)^(-1/2) G`!)*

## Minimal Clean-Room Pseudocode

```python
import math

# Conceptual SOAP step for a 2D weight matrix (update Q_L, Q_R every `precond_freq` steps)
def soap_step(G, Q_L, Q_R, m, v, step: int, beta1=0.95, beta2=0.95, eps=1e-8):
    G_rot = Q_L.T @ G @ Q_R
    m.mul_(beta1).add_(G_rot, alpha=1.0 - beta1)
    v.mul_(beta2).addcmul_(G_rot, G_rot, value=1.0 - beta2)
    bc1 = 1.0 - beta1 ** step
    bc2 = 1.0 - beta2 ** step
    U_rot = (m / bc1) / ((v.sqrt() / math.sqrt(bc2)) + eps)
    return Q_L @ U_rot @ Q_R.T  # Rotate bias-corrected Adam update back to parameter space
```

## Hyperparameter Knobs & Safe Defaults

- **Preconditioner update frequency `f`:** `f = 10` to `50` steps amortizes QR/eigh compute to `<5–10%` step overhead.
- **One-sided SOAP for huge matrices:** If one dimension is massive (e.g., `d_ff = 16384` or vocab `128K`), only maintain the preconditioner on the smaller dimension (`<= 4096`) to cap HBM and `O(d^3)` eigen cost.

## 100-Step Smoke Test

- Verify `Q_L` and `Q_R` remain orthonormal (`||Q_L^T Q_L - I|| < 1e-4` in FP32) and confirm SOAP reaches lower training loss than AdamW by step `500–1,000` on a `150M` proxy run.

## Tradeoffs, Failure Modes & Scale Behavior

- **Memory cost:** Stores `L, R, Q_L, Q_R` (`2 * (m^2 + n^2)` floats) on top of Adam's `m, v`—meaning **substantially higher optimizer HBM** than `muon-optimizer` (which requires zero `L/R/Q` state and beat SOAP on large-scale systems ergonomics in 2025–2026).
- Still a top-tier baseline in data-constrained or medium-scale (`<10B`) runs where compute-per-token efficiency outweighs optimizer memory.
