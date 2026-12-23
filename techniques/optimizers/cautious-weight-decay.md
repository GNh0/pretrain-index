---
id: cautious-weight-decay
name: Cautious Weight Decay (CWD)
category: optimizers
modalities:
  - modality-agnostic
era: 2025
summary: "Gates decoupled decay using the sign of the preconditioned direction times the weight, leaving the data update unchanged."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - stability
evidence_tier: T1_replicated_ablation
aliases:
  - CWD
  - Sign-Gated Weight Decay
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off: [systems-throughput]
step_overhead: moderate
blast_radius: optimizer-loop
symptoms_addressed:
  - late-stage-plateau
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - adamw-decoupled
    - muon-optimizer
    - polar-express-and-normuon
  conflicts_with: []
  evolved_from:
    - adamw-decoupled
observations:
  - source_label: "Cautious Weight Decay (Chen et al., ICLR 2026)"
    date: "2025-10"
    scale:
      params_total: "338M, 986M and 2B Transformers on C4"
      precision: "bf16"
    outcome: positive
    metric: "validation_loss"
    delta: "Lower final validation loss with cautious decay across AdamW, Lion and Muon."
    notes: "The authors reused the tuned baseline hyperparameters for each comparison."
    source_url: "https://arxiv.org/abs/2510.12402"
    locator: "Section 4, Figure 4 and Appendix G"
  - source_label: "modded-nanogpt (Cautious WD)"
    date: "2025-11"
    scale:
      params_total: "124M"
      tokens: "<350M"
      precision: "bf16"
    outcome: positive
    metric: "wall_clock_to_3.28_val_loss"
    delta: "The record lists cautious decay with an LR-linked schedule."
    notes: "The record combines multiple changes and does not isolate the runtime of the mask."
    source_url: "https://github.com/KellerJordan/modded-nanogpt"
    locator: "README techniques list"
sources:
  - title: "Cautious Weight Decay"
    url: "https://arxiv.org/abs/2510.12402"
    kind: paper
  - title: "modded-nanogpt"
    url: "https://github.com/KellerJordan/modded-nanogpt"
    kind: repository
---

## Mechanism

Let `u` be the optimizer direction before decay and before multiplying by `-lr`. Cautious weight decay (CWD) applies shrinkage when `u * w >= 0`. Thus a positive weight with a negative direction can grow without fighting shrinkage. A zero direction still permits decay under this convention. A missing gradient normally skips the entire step.

## Minimal Clean-Room Pseudocode

```python
import torch

@torch.no_grad()
def cautious_weight_decay_step(param, update, lr, wd):
    if update.shape != param.shape:
        raise ValueError("Expected a direction for each weight")
    u = update.float()
    if wd:
        w = param.float()
        aligned = (u * w >= 0)
        u = u.add(w * aligned, alpha=wd)
    param.add_(u, alpha=-lr)
```

## Practitioner Gotchas

Keep `@torch.no_grad()` on the update. Mutating a leaf `nn.Parameter` with gradient tracking enabled raises `RuntimeError: a leaf Variable that requires grad is being used in an in-place operation`. Compute the mask on the original FP32 master weight. This helper owns both decay and the data update. Calling AdamW again would step twice.

Masking uses temporary storage even though persistent state is unchanged. Avoid eager per-tensor Python loops under tight budgets. Batch arithmetic by device and dtype with `torch._foreach_*` where supported, or fuse the mask into the update. Foreach alone need not fuse comparisons. Measure against `torch.optim.AdamW(..., fused=True)` where available.

## Hyperparameter Knobs & Safe Defaults

Begin with the baseline decay and preserve no-decay groups. Log how much squared weight mass is selected. A count of active coordinates alone cannot justify doubling decay.

## 100-Step Smoke Test

For `w=[1, 1, -1, -1]` and `u=[1, -1, 1, -1]`, only the first and last entries decay. Check zero directions separately. With `wd=0` recover the ordinary data update. Track weight norms and validation loss against unconditional decay.

## When NOT to Use

Skip CWD for groups with no decay or when the optimizer exposes only the final signed step including regularization. Keep fused AdamW when the added mask costs more time than the convergence gain.
