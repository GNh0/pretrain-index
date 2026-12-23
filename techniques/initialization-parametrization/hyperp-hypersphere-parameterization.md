---
id: hyperp-hypersphere-parameterization
name: "HyperP (Transferable Hypersphere Parameterization for Muon & MoE)"
category: initialization-parametrization
modalities:
  - text
era: 2026
summary: "Transfers optimal learning rates across model width, depth, training tokens, and MoE granularity under Frobenius-sphere-constrained Muon optimization, proving weight decay is a first-order no-op on the sphere, keeping Depth-muP, and introducing SqrtGate for RMS-preserving MoE scaling."
optimizes:
  - stability
  - compute-efficiency
  - sample-efficiency
evidence_tier: T2_single_ablation
aliases:
  - HyperP
  - Hypersphere Parameterization
  - SqrtGate
secondary_categories:
  - optimizers
  - moe-routing
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
step_overhead: high-unless-fused
blast_radius: optimizer-loop
symptoms_addressed:
  - hp-transfer-failure
  - loss-spike
  - moe-router-collapse
edges:
  requires:
    - muon-optimizer
    - mup-and-completep
  synergizes_with:
    - spectral-sphere-constrained-residuals
    - ngpt-hyperspherical-transformer
    - moe-aux-load-balance-loss
  conflicts_with: []
  evolved_from:
    - mup-and-completep
    - muon-optimizer
observations:
  - source_label: "Rethinking Language Model Scaling under Transferable Hypersphere Optimization (Ren et al., 2026)"
    date: "2026-04"
    scale:
      params_total: "Compute scaling up to 6e21 FLOPs (dense & MoE)"
      precision: "bf16"
    outcome: positive
    metric: "compute_efficiency_and_hp_transfer"
    delta: "Single base LR tuned at smallest scale transferred across all compute budgets, yielding 1.58x compute efficiency over a strong Muon baseline at 6e21 FLOPs with bounded, non-increasing Z-values, output RMS, and activation outliers"
    notes: "Proves weight decay is a first-order no-op on the Frobenius sphere, confirms Depth-muP remains necessary, recovers the 0.32 data-scaling LR exponent, introduces SqrtGate for MoE granularity scaling, and enables substantially larger auxiliary load-balancing weights."
    source_url: "https://arxiv.org/abs/2603.28743"
    locator: "Abstract, v2 (submitted 2026-03-30, revised 2026-04-05)"
assumptions:
  relies_on:
    - "Constraining 2D weight matrices to fixed Frobenius-norm spheres removes norm drift as a confounding factor in scaling laws."
    - "Depth-muP residual scaling remains necessary alongside spherical weights to keep feature updates balanced across depth."
  why_it_stalled: "Published March 2026; adoption across 100B-1T+ frontier production recipes is ongoing."
sources:
  - title: "Rethinking Language Model Scaling under Transferable Hypersphere Optimization"
    url: "https://arxiv.org/abs/2603.28743"
    kind: paper
---

## Mechanism

Standard μP hyperparameter transfer was developed primarily for first-order optimizers (AdamW) and does not structurally prevent late-stage norm growth, logit Z-value drift, or activation outliers. **HyperP** combines **Frobenius-sphere-constrained Muon optimization** with width/depth/data/MoE-granularity scaling rules:

1. **Frobenius-sphere retraction:** After each orthogonalized Muon step, each 2D weight matrix $W$ is projected back onto a sphere of fixed target radius $R$:

$$
W_{t+1} = R \cdot \frac{W_t - \eta \, \Delta_t}{\|W_t - \eta \, \Delta_t\|_F}
$$

HyperP proves that **decoupled weight decay is a first-order no-op** on this fixed-norm sphere (since radial shrinkage is immediately undone by re-normalization).
2. **Transferable LR & Depth-μP:** Depth-μP remains required alongside the sphere constraint. Under HyperP, a **single base learning rate** tuned at the smallest proxy scale transfers cleanly across width, depth, tokens, and MoE granularity—and optimal LR follows the same **0.32 data-scaling power-law exponent** previously observed for AdamW.
3. **SqrtGate for MoE granularity scaling:** When splitting MoEs into $G$ finer-grained experts with top-$k$ routing, naive softmax gating changes output RMS as granularity varies. **SqrtGate** rescales gating weights derived from the hypersphere constraint to preserve output RMS across MoE granularities, and hypersphere-constrained weights tolerate **substantially larger auxiliary load-balancing weights** without hurting language modeling loss.

## Minimal Clean-Room Pseudocode

```python
import math
import torch

def hyperp_sphere_step(
    w: torch.Tensor,          # [d_out, d_in] 2D weight matrix
    ortho_update: torch.Tensor,  # Muon orthogonalized update direction
    lr: float,
    target_frob: float,       # Fixed sphere radius R (scaled per HyperP width rule)
) -> torch.Tensor:
    """Frobenius-sphere-constrained Muon update (weight decay is first-order no-op)."""
    w_cand = w - lr * ortho_update
    norm = w_cand.float().norm().clamp_min(1e-12)
    return (w_cand.float() * (target_frob / norm)).to(w.dtype)

def sqrt_gate_moe_weights(router_logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Conceptual SqrtGate: RMS-preserving MoE gating weights across granularities."""
    topk_vals, topk_idx = torch.topk(router_logits.float(), k=top_k, dim=-1)
    probs = torch.softmax(topk_vals, dim=-1)
    # Square-root weighting keeps sum(w_i^2) = 1.0 -> preserves output RMS for uncorrelated experts
    weights = torch.sqrt(probs.clamp_min(1e-12))
    return weights.to(router_logits.dtype), topk_idx
```

## Hyperparameter Knobs & Safe Defaults

- **Weight decay:** Set `weight_decay = 0.0` on Frobenius-sphere-constrained matrices (first-order no-op under projection).
- **Base LR transfer:** Tune one base LR at the smallest proxy scale and scale with tokens via exponent `~0.32` alongside Depth-μP residual scaling.
- **MoE aux-loss weight:** Hypersphere constraints allow significantly larger auxiliary load-balancing loss coefficients than unconstrained models, yielding both strong loss and tight expert balance.

## 100-Step Smoke Test

- Log `||W||_F / target_frob` for every constrained 2D matrix across 100 steps: must stay strictly `1.000 ± 1e-4`.
- Log attention logit Z-values, block output RMS, and max activation outliers: all three should remain bounded and non-increasing with steps and across a 2× width-scaling probe.
- Check `sqrt_gate_moe_weights`: confirm `weights.pow(2).sum(dim=-1)` equals `1.0` for every token regardless of `top_k`.

## Tradeoffs, Failure Modes & Scale Behavior

- **Unconstrained vs spherical:** Requires maintaining sphere projection in FP32 norm arithmetic inside the optimizer step; skipping Depth-μP breaks transfer across depth even on the sphere.
- **MoE synergy:** Particularly strong for fine-grained MoEs up to `6e21` FLOPs (`1.58×` compute efficiency vs strong Muon baseline), solving both expert balance and activation-outlier growth simultaneously.
