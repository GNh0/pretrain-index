---
id: lion-sign-momentum
name: Lion (Evolved Sign Momentum Optimizer)
category: optimizers
modalities:
  - vision
  - multimodal
  - text
era: 2023
summary: "Replaces AdamW's second moment with elementwise sign(interpolate(m, g)) updates and tracks only a single momentum buffer (50% less optimizer memory than AdamW), winning strongly on large-batch vision/diffusion pre-training while proving sensitive to LR/WD scaling in LLMs."
optimizes:
  - systems-throughput
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Lion Optimizer
  - Sign Momentum
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - stability
step_overhead: low
blast_radius: optimizer-loop
symptoms_addressed:
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - cautious-weight-decay
  conflicts_with: []
  evolved_from:
    - adamw-decoupled
observations:
  - source_label: "Symbolic Discovery of Optimization Algorithms (Chen et al., Google, NeurIPS 2023)"
    date: "2023-02"
    scale:
      params_total: "ViT-B/L/H, Diffusion, 1.1B-7.5B LLMs"
      precision: "bf16"
    outcome: positive
    metric: "accuracy_and_memory"
    delta: "Cut optimizer state memory by 50% vs AdamW and delivered major speedups on ViT/CLIP/Diffusion pre-training (up to 2x-5x fewer steps on ViT/diffusion), with modest or matched gains on LLMs"
    notes: "Requires 3x-10x smaller LR and 3x-10x larger weight decay than AdamW so that lr * wd stays constant!"
    source_url: "https://doi.org/10.52202/075280-2140"
    locator: "Section 3-4, Table 1-4"
sources:
  - title: "Symbolic Discovery of Optimization Algorithms"
    url: "https://doi.org/10.52202/075280-2140"
    kind: paper
---

## Mechanism

Discovered via evolutionary program search over optimizer update rules, **Lion** drops Adam's second-moment buffer `v_t` entirely and uses `sign(...)` so every parameter coordinate receives an update of uniform magnitude `±lr` (effectively an L-infinity steepest descent step):

```
c_t = beta1 * m_{t-1} + (1 - beta1) * g_t
w_t = w_{t-1} * (1 - lr * wd) - lr * sign(c_t)
m_t = beta2 * m_{t-1} + (1 - beta2) * g_t
```

Notice the clever decoupled momentum trick: `c_t` uses `beta1 = 0.9` for the update direction, while the stored state `m_t` uses slower `beta2 = 0.99` to remember long-term direction!

## Minimal Clean-Room Pseudocode

```python
import torch

@torch.no_grad()
def lion_step(p: torch.Tensor, g: torch.Tensor, m: torch.Tensor, lr: float, wd: float, beta1: float = 0.9, beta2: float = 0.99):
    p.mul_(1.0 - lr * wd)
    update = m.mul(beta1).add(g, alpha=1.0 - beta1).sign_()
    p.add_(update, alpha=-lr)
    m.mul_(beta2).add_(g, alpha=1.0 - beta2)
```

## Hyperparameter Knobs & Safe Defaults

- **Mandatory LR / WD conversion rule (most common failure mode!):** Because `sign(c)` has RMS = `1.0` (much larger than Adam's typical update RMS `~0.1–0.3`), you MUST set **`lr_lion ≈ lr_adamw / 3` to `lr_adamw / 10`** and **`wd_lion ≈ wd_adamw * 3` to `wd_adamw * 10`** so the effective decay product `lr * wd` remains unchanged!
- **LLM betas:** Use `(beta1=0.95, beta2=0.98)` for large language models (more stable than vision default `0.9, 0.99`).

## 100-Step Smoke Test

- Verify `lr * wd` matches your AdamW baseline closely and monitor global loss variance across steps: if loss oscillates wildly in the first 200 steps, either `lr` is too high (forgot the `3×–10×` reduction!) or batch size is too small (`Lion` thrives on large batches!).

## Tradeoffs, Failure Modes & Scale Behavior

- **Modality split:** Lion shines brightest in **Vision (ViT/CLIP) and Diffusion** pre-training at large batch sizes; in **text LLMs**, controlled community ablations found Lion often ties or slightly trails tuned AdamW at small batch sizes and is now dominated on 2D matrices by `muon-optimizer`.
