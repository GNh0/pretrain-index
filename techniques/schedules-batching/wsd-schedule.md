---
id: wsd-schedule
name: Warmup-Stable-Decay (WSD) Learning Rate Schedule
category: schedules-batching
modalities:
  - modality-agnostic
era: 2024
summary: "Replaces fixed-horizon cosine decay with a linear warmup, an open-ended constant peak-LR stable phase, and a short final cooldown/annealing decay phase (10-20% of tokens), enabling continual extension and rapid data-mix ablation."
optimizes: [sample-efficiency, compute-efficiency]
evidence_tier: T1_replicated_ablation
aliases:
  - WSD
  - Trapezoidal LR Schedule
  - Cooldown / Annealing Schedule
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
  - late-stage-plateau
  - hp-transfer-failure
edges:
  requires: []
  synergizes_with:
    - adamw-decoupled
    - muon-optimizer
  conflicts_with: []
  evolved_from:
    - cosine-lr-schedule
observations:
  - source_label: "MiniCPM (Hu et al.)"
    date: "2024-04"
    scale:
      params_total: "0.04B-2.4B"
      tokens: "1T"
      precision: "bf16"
    outcome: positive
    metric: "val_loss"
    delta: "Matched or beat fixed-horizon Cosine LR (compared on 0.036B models) while allowing branching decay checkpoints at any token budget"
    notes: "Showed sharp loss drop during the final 10% decay phase, especially when paired with higher-quality annealing data."
    source_url: "https://arxiv.org/abs/2404.06395"
    locator: "Section 4.1-4.3, Figure 4-5"
  - source_label: "2 OLMo 2 Furious (AllenAI)"
    date: "2025-01"
    scale:
      params_total: "7B-32B"
      tokens: "4T-6T"
      precision: "bf16"
    outcome: positive
    metric: "downstream_benchmarks"
    delta: "Linear cooldown over curated mid-training mix + model souping yielded major math/code/QA lifts"
    notes: "Multiple independent annealing branches can be launched from the same stable checkpoint and averaged (model souping)."
    source_url: "https://arxiv.org/abs/2501.00656"
    locator: "Section 4"
sources:
  - title: "MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies"
    url: "https://arxiv.org/abs/2404.06395"
    kind: paper
  - title: "2 OLMo 2 Furious"
    url: "https://arxiv.org/abs/2501.00656"
    kind: report
---

## Mechanism

Warm up to a peak, hold it while the training horizon is open, then branch from a saved stable checkpoint for cooldown. The example uses a square-root curve that drops faster early in cooldown than a linear tail.

## Minimal Clean-Room Pseudocode

```python
import math

def wsd_lr(step, warmup_steps, stable_steps, decay_steps, max_lr, min_lr=0.0):
    start = warmup_steps + stable_steps
    if min(warmup_steps, stable_steps) < 0 or start < 1 or decay_steps < 1:
        raise ValueError("Reserve a peak and a cooldown")
    if not 0 <= step < start + decay_steps or not 0 <= min_lr <= max_lr:
        raise ValueError("Invalid step or learning rate")
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step < start:
        return max_lr
    progress = (step - start + 1) / decay_steps
    return min_lr + (max_lr - min_lr) * (1 - math.sqrt(progress))
```

## Practitioner Gotchas

Set each PyTorch group's LR before the optimizer step, preserving LR ratios. Count successful updates from zero. A floor of zero makes the last weight update a no-op. Save the optimizer, scheduler position, data cursor and RNG state before branching. With batch ramps, a fixed share of updates need not represent the same share of tokens.

## Hyperparameter Knobs & Safe Defaults

Try a cooldown of 10–20% of tokens. Compare linear and square-root tails at equal budgets. Hold the data mixture fixed when isolating schedule effects.

## 100-Step Smoke Test

With 5 warmup, 75 stable and 20 decay updates, check the peak at indices 4 and 79, a drop at 80 and the floor at 99. Replay from the stable checkpoint and compare rates.

## When NOT to Use

Skip a long plateau when the budget leaves too few updates for cooldown. Compare completed tails before ranking WSD against a cosine run.
