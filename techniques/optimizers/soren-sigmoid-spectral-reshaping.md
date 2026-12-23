---
id: soren-sigmoid-spectral-reshaping
name: "Soren (Sigmoid Spectral Reshaping via Soft Newton-Schulz)"
category: optimizers
modalities:
  - text
era: 2026
summary: "Replaces Muon's near-hard singular-spectrum flattening with a bounded, monotone sigmoid spectral map computed via finite-depth Soft Newton-Schulz (SNS) polynomials (no SVD), preserving relative magnitude between dominant and tail gradient modes with relative-smoothness and PL convergence guarantees."
optimizes:
  - stability
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - Soren
  - Soft Newton-Schulz
  - Sigmoid Spectral Reshaping
secondary_categories: []
scale_regimes:
  - small-mid
scaling_verdict: untested-at-scale
trades_off: []
step_overhead: high-unless-fused
blast_radius: optimizer-loop
symptoms_addressed:
  - loss-spike
  - slow-convergence
edges:
  requires:
    - muon-optimizer
  synergizes_with:
    - qk-norm
  conflicts_with: []
  evolved_from:
    - muon-optimizer
observations:
  - source_label: "Orthogonal Witness Control for Muon Optimization via Sigmoid Spectral Reshaping (Van et al., 2026)"
    date: "2026-09"
    scale:
      params_total: "LLM pre-training, SFT, and DPO benchmarks (exact table deltas pending PDF check)"
      precision: "bf16"
    outcome: positive
    metric: "loss_and_robustness_vs_muon"
    delta: "Improved effectiveness and robustness against established optimizers across LLM pre-training, SFT, and DPO (exact numeric deltas omitted until full paper table verification)"
    notes: "Introduces finite-depth Soft Newton-Schulz (SNS) polynomial realization of the sigmoid spectral map with convergence guarantees under relative smoothness and metric PL geometry."
    source_url: "https://arxiv.org/abs/2609.33194"
    locator: "Abstract, submitted 2026-09-27"
assumptions:
  relies_on:
    - "Flattening all singular values equally toward 1 discards useful signal-to-noise ordering between dominant gradient directions and noisy tail modes."
    - "A smooth monotone sigmoid map can be approximated accurately with finite-depth matrix polynomials (SNS) without explicit SVD."
  why_it_stalled: "Published late September 2026; exact pre-training table numbers and 10B-100B+ frontier evaluations remain pending."
sources:
  - title: "Orthogonal Witness Control for Muon Optimization via Sigmoid Spectral Reshaping"
    url: "https://arxiv.org/abs/2609.33194"
    kind: paper
---

## Mechanism

Standard `muon-optimizer` runs Newton-Schulz iterations that drive the singular values of a gradient momentum matrix $G = U \Sigma V^\top$ toward a near-constant value (`≈1`), approximating the polar factor $U V^\top$. While this prevents dominant directions from overpowering optimization, **flattening the entire spectrum discards relative magnitude information**—amplifying noisy, tiny tail singular values up to the same step magnitude as strong informative modes.

**Soren (Spectral Orthogonal Reshaping)** preserves the singular subspaces $U, V$ of the gradient momentum matrix while applying a **bounded, monotone sigmoid reshaping function** $\phi(\sigma)$ to its singular values:

$$
\text{Soren}(G) = U \, \phi(\Sigma) \, V^\top, \quad \phi(\sigma) \text{ monotone, bounded, smoothly compressing large } \sigma
$$

- **Relative ordering preserved:** Large singular values are smoothly compressed (preventing exploding spectral steps), while tiny noisy tail singular values remain strictly smaller than dominant modes instead of being blown up to `1.0`.
- **Positive-definite preconditioning theory:** Interpreting Soren as a positive-definite preconditioned gradient method yields convergence guarantees under relative smoothness and metric Polyak-Lojasiewicz (PL) geometry.
- **SVD-free Soft Newton-Schulz (SNS):** Realizes $\phi(\Sigma)$ using a **finite-depth polynomial matrix iteration** (no explicit SVD), keeping GPU Tensor Core efficiency comparable to standard Muon.

## Minimal Clean-Room Pseudocode

```python
import torch

def soren_sigmoid_spectral_ref(
    g: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Exact SVD reference illustrating Soren's monotone bounded sigmoid spectral map.

    Production training replaces explicit SVD with a finite-depth Soft Newton-Schulz
    (SNS) polynomial approximation as derived in arXiv:2609.33194.
    """
    gf = g.float()
    # Normalize by Frobenius norm so singular values lie on a stable dimensionless scale
    frob = gf.norm().clamp_min(1e-8)
    gn = gf / frob
    u, s, vh = torch.linalg.svd(gn, full_matrices=False)
    # Odd monotone bounded map: tanh(s / tau) preserves sign/order, suppresses tiny noise,
    # and smoothly saturates dominant modes (equivalent to 2*sigmoid(2*s/tau) - 1)
    s_new = torch.tanh(s / temperature)
    return ((u * s_new.unsqueeze(-2)) @ vh).to(g.dtype)
```

## Hyperparameter Knobs & Safe Defaults

- **Spectral temperature / softness:** Controls interpolation between linear/SGD-like updates (large temperature, nearly preserves relative ratios) and hard Muon orthogonalization (small temperature, flattens spectrum toward `1.0`).
- **SNS polynomial depth:** Match standard Newton-Schulz iteration budget (`5` matrix iterations) as an initial throughput baseline; inspect approximation error against the exact SVD curve on representative gradient matrices.

## 100-Step Smoke Test

- Compute the singular values of `soren_sigmoid_spectral_ref(G)` vs standard Newton-Schulz on a matrix with spectrum `[10, 1, 0.1, 0.01]`: verify output singular values stay **strictly monotone increasing** (tail mode `0.01` is *not* inflated to match dominant mode `10`) and bounded above.
- Confirm the inner product $\langle \text{Soren}(G), G \rangle > 0$ at every step (descent-direction guarantee).

## Tradeoffs, Failure Modes & Scale Behavior

- **Unverified frontier deltas:** Only abstract-level claims are recorded here pending full table extraction from `arXiv:2609.33194` PDF; benchmark head-to-head against `muon-optimizer` and `polar-express-and-normuon` before scaling.
- **Polynomial approximation range:** Finite-depth SNS polynomials require reliable input norm scaling so matrix singular values remain inside the polynomial's monotone convergence interval.
