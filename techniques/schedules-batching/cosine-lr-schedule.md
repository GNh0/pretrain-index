---
id: cosine-lr-schedule
name: Warmup + Matched-Horizon Cosine Learning Rate Decay
category: schedules-batching
modalities:
  - modality-agnostic
era: 2016
summary: "Linearly warms up LR from 0 to peak lr_max and smoothly decays along a half-cosine curve to min_lr (typically 0.1 * lr_max or 0.0) matched strictly to the total token budget T; foundational baseline now increasingly superseded by horizon-free WSD schedules."
optimizes:
  - sample-efficiency
  - stability
evidence_tier: T1_replicated_ablation
aliases:
  - Cosine Decay
  - SGDR Cosine Schedule
  - Matched Cosine
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
step_overhead: zero
blast_radius: config-only
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - adamw-decoupled
    - chinchilla-isoflop-scaling
  conflicts_with:
    - schedule-free-optimization
    - linear-decay-to-zero-and-rsqrt-schedules
  evolved_from: []
observations:
  - source_label: "SGDR: Stochastic Gradient Descent with Warm Restarts (Loshchilov & Hutter, ICLR 2017)"
    date: "2016-08"
    scale:
      params_total: "CIFAR / ImageNet baselines"
      precision: "fp32"
    outcome: positive
    metric: "test_error"
    delta: "Introduced cosine annealing schedule, outperforming step-wise LR drops on deep networks"
    notes: "Modern LLM pre-training uses a single-cycle half-cosine (no restarts) preceded by linear warmup."
    source_url: "https://arxiv.org/abs/1608.03983"
    locator: "Section 3-4"
  - source_label: "Training Compute-Optimal LLMs / Chinchilla (Hoffmann et al., 2022)"
    date: "2022-03"
    scale:
      params_total: "70M -> 70B"
      tokens: "5B -> 1.4T"
      precision: "bf16"
    outcome: positive
    metric: "val_loss_vs_cycle_mismatch"
    delta: "Overestimating the training horizon by more than 25% produced clear loss degradation in the reported cycle-length sweep."
    notes: "Figure A1 compares six cycle lengths at two training budgets. The threshold is empirical."
    source_url: "https://doi.org/10.52202/068431-2176"
    locator: "Appendix B, Figure A1"
sources:
  - title: "SGDR: Stochastic Gradient Descent with Warm Restarts"
    url: "https://arxiv.org/abs/1608.03983"
    kind: paper
  - title: "Training Compute-Optimal Large Language Models"
    url: "https://doi.org/10.52202/068431-2176"
    kind: paper
---

## Mechanism

After warmup, one half-cosine connects the peak to a chosen floor. Matching the decay duration to the planned update budget avoids stopping partway through a long cycle.

## Minimal Clean-Room Pseudocode

```python
import math

def cosine_lr(step, warmup_steps, total_steps, max_lr, min_lr_ratio=0.1):
    peak = max(0, warmup_steps - 1)
    if not 0 <= step < total_steps or warmup_steps < 0 or peak >= total_steps - 1:
        raise ValueError("Reserve a peak and at least one decay interval")
    if not 0 <= min_lr_ratio <= 1 or max_lr < 0:
        raise ValueError("Invalid learning rate or floor ratio")
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    u = (step - peak) / (total_steps - 1 - peak)
    floor = max_lr * min_lr_ratio
    return floor + (max_lr - floor) * (1 + math.cos(math.pi * u)) / 2
```

## Practitioner Gotchas

Use zero-based optimizer updates. Set LR before `optimizer.step()` when driving this function manually. If using `LambdaLR`, return a multiplier for each base LR and step the scheduler after a successful optimizer step. Avoid advancing on accumulation microbatches or skipped updates. Resume with the original horizon and scheduler state.

## Hyperparameter Knobs & Safe Defaults

Start with a floor ratio of `0.1`. Test lower floors against mixed-domain validation and check warmup against the actual global batch. At zero LR the last step updates no weights, including decoupled decay.

## 100-Step Smoke Test

With five warmup steps, check the logged group rate at index 0 (one fifth of peak), 4 (peak) and 99 (floor). Verify no rebound and matching rates after resume.

## When NOT to Use

For an unknown stop date or repeated cooldown branches, consider WSD. Extending a completed cosine run requires an explicit decision about warmup and the new peak.
