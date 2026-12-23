---
id: linear-decay-to-zero-and-rsqrt-schedules
name: "Linear Decay-to-Zero (D2Z), `1-sqrt` Cooldown & Inverse-Sqrt (rsqrt) Schedules"
category: schedules-batching
modalities:
  - modality-agnostic
era: 2024
summary: "Compares fixed-horizon linear decay to zero, a late square-root cooldown and inverse-square-root decay. The choice controls when the learning rate falls and how much flexibility remains to extend training."
optimizes: [compute-efficiency, sample-efficiency]
evidence_tier: T1_replicated_ablation
aliases:
  - D2Z
  - Straight to Zero
  - Linear Decay to Zero
  - 1-sqrt Cooldown
  - rsqrt Schedule
secondary_categories:
  - scaling-laws
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: regime-dependent
trades_off: [downstream-inference]
step_overhead: zero
blast_radius: config-only
symptoms_addressed:
  - late-stage-plateau
  - hp-transfer-failure
edges:
  requires: []
  synergizes_with:
    - wsd-schedule
    - checkpoint-averaging-wsm
    - weight-decay-ema-timescale-scaling
  conflicts_with:
    - cosine-lr-schedule
  evolved_from:
    - cosine-lr-schedule
observations:
  - source_label: "Straight to Zero: Why Linearly Decaying the Learning Rate to Zero Works Best for LLMs (Bergsma et al., Cerebras, 2025)"
    date: "2025-02"
    scale:
      params_total: "LLM scaling suite across compute-optimal budgets"
      hardware: "Cerebras CS-3"
    outcome: positive
    metric: "loss_at_different_token_budgets"
    delta: "With a 610M model, D2Z at 80 tokens per parameter achieved lower loss than 10x decay at 200 tokens per parameter."
    notes: "Framed AdamW as an EMA balancing early bias reduction (high LR) and late variance reduction (decay to zero)."
    source_url: "https://arxiv.org/abs/2502.15938"
    locator: "Abstract, Section 2-4"
  - source_label: "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations (Hägele et al., 2024)"
    date: "2024-05"
    scale:
      params_total: "210M-3B LLMs"
      precision: "bf16"
    outcome: positive
    metric: "scaling_law_reuse_and_final_val_loss"
    delta: "Constant LR followed by a short `1-sqrt` cooldown matched or outperformed fixed-horizon cosine schedules while allowing checkpoint reuse across arbitrary durations"
    notes: "Pairing constant LR with Stochastic Weight Averaging (SWA) reduced cooldown cost even further."
    source_url: "https://arxiv.org/abs/2405.18392"
    locator: "Abstract, Section 3-4"
  - source_label: "Scaling Vision Transformers (Zhai et al., 2021)"
    date: "2021-06"
    scale:
      params_total: "ViT-B to ViT-G (2B)"
    outcome: positive
    metric: "open_ended_training_and_cooldown"
    delta: "Showed inverse-sqrt (`rsqrt`) decay followed by short linear cooldown to zero enables infinite-horizon pretraining with flexible branch-off checkpoints"
    notes: "Canonical predecessor to modern WSD cooldown workflows."
    source_url: "https://arxiv.org/abs/2106.04560"
    locator: "Section 3 (Reciprocal Square-Root Schedule)"
assumptions:
  relies_on:
    - "Target training stop step `T` (or cooldown window `T_decay`) is known when decaying all the way to `0`."
    - "Post-training / continued pretraining after a `lr=0` checkpoint will explicitly re-warmup the LR rather than resuming at `0`."
sources:
  - title: "Straight to Zero: Why Linearly Decaying the Learning Rate to Zero Works Best for LLMs"
    url: "https://arxiv.org/abs/2502.15938"
    kind: paper
  - title: "Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations"
    url: "https://arxiv.org/abs/2405.18392"
    kind: paper
  - title: "Scaling Vision Transformers"
    url: "https://arxiv.org/abs/2106.04560"
    kind: paper
---

## Mechanism

Linear D2Z goes from peak LR to zero across the remaining horizon. A warmup-stable-decay schedule holds the peak until a short `1 - sqrt(progress)` cooldown. Inverse-square-root decay allows the LR to decline without deciding a stop date, then optionally transitions to a linear tail from the current rate.

## Minimal Clean-Room Pseudocode

Use zero-based optimizer update indices. The last scheduled update is `total_steps - 1`. A zero endpoint deliberately leaves weights unchanged on that update, though optimizer moments may advance. To make zero a boundary after training instead, evaluate a curve with one additional step.

```python
import math

def get_lr(step, total_steps, warmup_steps, peak_lr, mode="linear_d2z",
           cooldown_frac=0.2, rsqrt_timescale=10000, min_lr=0.0):
    if not (0 <= step < total_steps and 0 <= warmup_steps < total_steps):
        raise ValueError("Invalid step or warmup")
    if not 0 <= min_lr <= peak_lr or rsqrt_timescale <= 0:
        raise ValueError("Invalid rate or timescale")
    if mode not in ("linear_d2z", "wsd_1_minus_sqrt", "rsqrt"):
        raise ValueError("Unknown schedule")
    peak_step = max(0, warmup_steps - 1)
    end = total_steps - 1
    if end <= peak_step or not 0 < cooldown_frac <= 1:
        raise ValueError("Reserve at least one decay interval")
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps
    if mode == "linear_d2z":
        fraction = (end - step) / (end - peak_step)
        return min_lr + (peak_lr - min_lr) * fraction
    tail = max(1, round(total_steps * cooldown_frac))
    start = end - tail
    if start < peak_step:
        raise ValueError("Cooldown overlaps warmup")
    u = max(0, step - start) / tail
    if mode == "wsd_1_minus_sqrt":
        return min_lr + (peak_lr - min_lr) * (1 - math.sqrt(u))
    elapsed = min(step, start) - peak_step
    base = peak_lr / math.sqrt(1 + elapsed / rsqrt_timescale)
    return min_lr + (max(base, min_lr) - min_lr) * (1 - u)
```

## Practitioner Gotchas

**In-distribution vs. out-of-distribution (OOD) over-annealing warning.** Bergsma et al. (2502.15938, Sections 3–4 and Appendix A) report wins on large web mixtures including SlimPajama at compute-optimal and longer budgets. The main runs fit within a single epoch of the web corpus. They do not establish a benefit for repeated passes over a small dataset. Late annealing on a narrow corpus can lower in-domain validation loss while worsening OOD perplexity. This transfer risk needs separate evaluation.

In AdamW, shrinkage is `lr * wd` and the data step also scales with LR. Both vanish at `min_lr=0.0`. Zero LR alone cannot explain a change in generalization. Compare a zero endpoint to `0.02–0.1 * peak_lr` on small or repeated corpora, following both in-domain and mixed-domain held-out loss through cooldown. A positive floor changes the schedule and can also allow further overfitting.

## Knobs & Hyperparameters

Tune peak LR separately for each curve. In PyTorch, write the rate into each optimizer group before stepping, preserving group multipliers. Advance the index once per successful optimizer update, including after gradient accumulation. Avoid a second scheduler overwriting it.

## 100-Step Smoke Test

Trace all three schedules with five warmup steps. Check peak at index 4, exact floor at 99, monotone post-peak rates and the actual logged group LRs. For the inverse-square-root tail, verify equal decrements from the branch point to the floor.

## When NOT to Use

Avoid a fixed D2Z horizon if the stopping budget is unknown or adaptation must continue without restarting LR. Keep a pre-cooldown checkpoint for new data mixtures.
