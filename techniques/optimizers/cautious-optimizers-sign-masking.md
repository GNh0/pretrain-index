---
id: cautious-optimizers-sign-masking
name: "Cautious Optimizers (C-AdamW / C-Lion Sign-Agreement Update Masking)"
category: optimizers
modalities:
  - modality-agnostic
era: 2024
summary: "Retains momentum updates that agree in sign with the current gradient and rescales by mask density. Decoupled weight decay remains a separate operation."
optimizes:
  - sample-efficiency
  - stability
evidence_tier: T2_single_ablation
aliases:
  - C-AdamW
  - C-Lion
  - Cautious AdamW
  - Sign-Masked Updates
secondary_categories:
  - training-stability
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off: [systems-throughput]
step_overhead: moderate
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
  - late-stage-plateau
edges:
  requires: []
  synergizes_with:
    - cautious-weight-decay
    - lion-sign-momentum
  conflicts_with: []
  evolved_from:
    - adamw-decoupled
observations:
  - source_label: "Cautious Optimizers: Improving Training with One Line of Code (Liang et al., 2024)"
    date: "2024-11"
    scale:
      params_total: "100M LLaMA on C4"
      tokens: "50B"
      seq_len: 1024
    outcome: positive
    metric: "evaluation_perplexity"
    delta: "At LR 0.01, AdamW scored 18.965 and C-AdamW 18.684. At LR 0.0003, Lion scored 21.401 and C-Lion 19.795."
    notes: "Matched token counts. This comparison does not measure elapsed time."
    source_url: "https://arxiv.org/abs/2411.16085"
    locator: "Section 3.2, Table 1"
  - source_label: "Fantastic Pretraining Optimizers and Where to Find Them (Wen et al., 2025)"
    date: "2025-09"
    scale:
      params_total: "0.1B-1.2B"
      tokens: "1x-8x Chinchilla"
    outcome: mixed
    metric: "fair_tuned_speedup_vs_adamw"
    delta: "Cautious AdamW was among the variance-reduced variants with modest gains over tuned AdamW."
    notes: "Compare at matched tuning budgets and include temporary memory and wall time."
    source_url: "https://arxiv.org/abs/2509.02046"
    locator: "Page 10, result 2 on variance reduction"
assumptions:
  relies_on:
    - "Batch size is large enough that current stochastic gradient `g_t` sign contains real directional signal rather than pure microbatch noise."
    - "Distinct from `cautious-weight-decay`: C-AdamW gates the *optimizer update* against the *gradient* (`u * g > 0`), whereas CWD gates *weight decay* against the *update* (`u * w >= 0`)."
  why_it_stalled: "A tuned fused AdamW baseline leaves little room for mask and density reduction overhead."
sources:
  - title: "Cautious Optimizers: Improving Training with One Line of Code"
    url: "https://arxiv.org/abs/2411.16085"
    kind: paper
  - title: "Fantastic Pretraining Optimizers and Where to Find Them"
    url: "https://arxiv.org/abs/2509.02046"
    kind: paper
---

## Mechanism

Cautious AdamW retains entries where the pre-decay direction `u` agrees with the accumulated gradient `g` in sign. Dividing by the retained fraction compensates for masking. The retained direction has nonnegative inner product with the current gradient. This does not guarantee a lower loss after a finite step with decay. Cautious weight decay instead gates shrinkage against the weight.

## Minimal Clean-Room Pseudocode

Supply FP32 parameters, unscaled dense gradients and persistent zero-initialized FP32 moments. Count only updates with a gradient for that parameter.

```python
import torch

@torch.no_grad()
def cautious_adamw_step(param, grad, m, v, step, lr, wd=0.1,
                        beta1=0.9, beta2=0.95, eps=1e-8, density_floor=0.1):
    if step < 1 or not 0 <= density_floor <= 1:
        raise ValueError("Use one-based steps and a density floor in [0, 1]")
    m.lerp_(grad, 1 - beta1)
    v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
    denom = (v / (1 - beta2**step)).sqrt_().add_(eps)
    u = (m / (1 - beta1**step)) / denom
    keep = (u * grad > 0).float()
    density = keep.mean().clamp_min(max(density_floor, 1 / keep.numel()))
    param.mul_(1 - lr * wd)
    param.add_(u * keep / density, alpha=-lr)
```

## Practitioner Gotchas

Keep `@torch.no_grad()` around parameter writes. In-place mutation of a leaf `nn.Parameter` with gradients enabled raises `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation`. Mask the direction after updating moments, leaving moment history intact. Use the gradient after accumulation and replica reduction.

Per-tensor eager masks, reductions and Python loops can erase gains against `torch.optim.AdamW(..., fused=True)`. Batch compatible moment arithmetic with `torch._foreach_*` where supported. A fused implementation must preserve the reduction domain. Shard-local density changes the rule unless the original tensor counts are reduced across shards.

## Knobs & Hyperparameters

Set `density_floor=0` for `numel / max(active, 1)` rescaling. The example's `0.1` floor is a guard that limits amplification to tenfold and changes the sparse-mask regime. Compare with the same LR, decay and batch as the baseline before retuning.

## 100-Step Smoke Test

An all-zero gradient should preserve finite moments and apply only decay even if momentum is nonzero. Check that sign disagreements produce zero data updates. Track per-layer density, direction RMS, temporary memory and time to target.

## When NOT to Use

Skip masking if noisy gradients lead to erratic active fractions, or when leaving a fused baseline costs more than the reduction in steps.
