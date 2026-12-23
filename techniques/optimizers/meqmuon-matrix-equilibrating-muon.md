---
id: meqmuon-matrix-equilibrating-muon
name: "MeqMuon (Matrix-Equilibrating Muon)"
category: optimizers
modalities:
  - text
era: 2026
summary: "Extends row-only normalized Muon (NorMuon) to automatic dual row- and column-equilibrating normalization tailored to arbitrary update-matrix imbalance patterns, eliminating AdamW second-moment storage while outperforming AdamW and vanilla Muon in LLM pre-training convergence."
optimizes:
  - compute-efficiency
  - systems-throughput
  - stability
evidence_tier: T2_single_ablation
aliases:
  - MeqMuon
  - Matrix-Equilibrating Muon
secondary_categories: []
scale_regimes:
  - small-mid
scaling_verdict: untested-at-scale
trades_off: []
step_overhead: high-unless-fused
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
  - oom-activation-memory
edges:
  requires:
    - muon-optimizer
  synergizes_with:
    - polar-express-and-normuon
    - qk-norm
  conflicts_with: []
  evolved_from:
    - muon-optimizer
    - polar-express-and-normuon
observations:
  - source_label: "MeqMuon: Matrix-Equilibrating Muon for LLM Pretraining (Shi, Wang & Li, 2026)"
    date: "2026-09"
    scale:
      params_total: "LLM pretraining benchmarks (exact table deltas pending PDF check)"
      precision: "bf16"
    outcome: positive
    metric: "convergence_and_optimizer_memory"
    delta: "Outperformed AdamW, Muon, and other baselines in LLM pretraining convergence while eliminating AdamW second-moment state storage (exact numeric deltas omitted until full paper table verification)"
    notes: "Balances both row and column magnitudes automatically for diverse matrix imbalance patterns without manual tuning."
    source_url: "https://arxiv.org/abs/2609.35701"
    locator: "Abstract, submitted 2026-09-28"
assumptions:
  relies_on:
    - "Orthogonalized Muon update matrices can still suffer severe magnitude imbalance across both rows and columns—not merely rows alone."
    - "Automatic dual row/column equilibration captures adaptive neuron-level scaling without maintaining full AdamW second-moment tensors."
  why_it_stalled: "Published late September 2026; independent replication at 10B-100B+ frontier scale and exact public table extraction remain pending."
sources:
  - title: "MeqMuon: Matrix-Equilibrating Muon for LLM Pretraining"
    url: "https://arxiv.org/abs/2609.35701"
    kind: paper
---

## Mechanism

Vanilla `muon-optimizer` applies Newton-Schulz orthogonalization to 2D gradient momentum matrices, equalizing singular values across spectral directions. However, orthogonalization preserves—and sometimes accentuates—spatial magnitude imbalance across individual output neurons (rows) or input channels (columns). `polar-express-and-normuon` addressed this partially with **row-wise** second-moment normalization, leaving **column-wise** and mixed imbalance patterns unhandled.

**MeqMuon** generalizes this into **automatic matrix equilibration**:

1. **Dual row- and column-magnitude balancing:** Tracks lightweight 1D row and column energy statistics (rather than a full `m × n` AdamW second-moment buffer) to rescale the orthogonalized update matrix symmetrically across both axes.
2. **Adaptive imbalance handling:** Automatically adjusts balancing across arbitrary row/column aspect ratios and imbalance patterns without manual per-layer tuning.
3. **Lower optimizer-state memory:** Eliminates full `m × n` second-moment storage compared to AdamW (`O(m + n)` auxiliary statistics instead of `O(mn)`).

## Minimal Clean-Room Pseudocode

```python
import torch

def meqmuon_equilibrate_sim(
    ortho_u: torch.Tensor,  # [m, n] orthogonalized Muon update
    row_v: torch.Tensor,    # [m, 1] EMA of squared row norms (FP32)
    col_v: torch.Tensor,    # [1, n] EMA of squared col norms (FP32)
    beta2: float = 0.95,
    eps: float = 1e-8,
    iters: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Conceptual Sinkhorn-style dual row/column equilibration for an orthogonalized update.

    Tracks only O(m + n) variance statistics instead of an O(m*n) AdamW second moment.
    Note: exact paper update equations should be verified against arXiv:2609.35701 PDF.
    """
    u = ortho_u.float()
    target_norm = u.norm().clamp_min(eps)
    r_v = beta2 * row_v + (1.0 - beta2) * u.pow(2).mean(dim=1, keepdim=True)
    c_v = beta2 * col_v + (1.0 - beta2) * u.pow(2).mean(dim=0, keepdim=True)
    # Alternating row/column RMS equilibration (conceptual Sinkhorn-style illustration)
    for _ in range(iters):
        u = u / (u.pow(2).mean(dim=1, keepdim=True).sqrt() + eps)
        u = u / (u.pow(2).mean(dim=0, keepdim=True).sqrt() + eps)
    # Apply smoothed inverse-RMS scaling when iters == 0, else blend with equilibrated update
    if iters == 0:
        u = ortho_u.float() / ((r_v.sqrt() + eps).sqrt() * (c_v.sqrt() + eps).sqrt())
    else:
        ema_scale = ((r_v.sqrt() + eps).sqrt() * (c_v.sqrt() + eps).sqrt()).clamp_min(eps)
        u = u / ema_scale.pow(0.25)
    # Preserve original Frobenius norm so the base Muon LR stays transferable
    u = u * (target_norm / u.norm().clamp_min(eps))
    return u.to(ortho_u.dtype), r_v, c_v
```

## Hyperparameter Knobs & Safe Defaults

- **EMA decay (`beta2`):** Start with `0.95` (matching NorMuon/AdamW pre-training conventions) for row/column variance tracking.
- **RMS norm matching:** Rescale the equilibrated matrix back to the target update RMS/Frobenius norm so the base Muon learning rate stays transferable across layer shapes.
- **Scope:** Apply only to 2D hidden weight matrices handled by Muon; retain AdamW for embeddings, `lm_head`, biases, and 1D norm parameters.

## 100-Step Smoke Test

- Inspect row-RMS and column-RMS dispersion (`max / median`) of updates before and after equilibration: confirm both row and column ratios compress cleanly toward `1.0`.
- Verify optimizer-state memory footprint matches `1` momentum matrix + `O(m + n)` vectors per 2D weight (strictly smaller than AdamW's `2` full matrices).
- Confirm zero NaNs on rectangular projections (e.g., `[1024, 4096]` and `[4096, 1024]`).

## Tradeoffs, Failure Modes & Scale Behavior

- **Unverified frontier deltas:** Only abstract-level qualitative results are recorded here pending full table extraction from `arXiv:2609.35701` PDF; test directly against `muon-optimizer` and `polar-express-and-normuon` on your target scale before adopting in large runs.
- **Extra reductions:** Adds row and column reductions per step (typically negligible compared to Newton-Schulz matmuls on large GEMMs, but worth fusing in Triton).
