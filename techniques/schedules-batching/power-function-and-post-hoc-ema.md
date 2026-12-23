---
id: power-function-and-post-hoc-ema
name: "Power-Function EMA & Post-Hoc EMA Profile Reconstruction (EDM2)"
category: schedules-batching
modalities:
  - modality-agnostic
era: 2023
summary: "Uses a power-law averaging window that grows with training progress. Periodic snapshots of different profiles allow approximate post-hoc reconstruction without retraining."
optimizes: [compute-efficiency, downstream-inference]
evidence_tier: T2_single_ablation
aliases:
  - Post-Hoc EMA
  - Power-Function EMA
  - EDM2 EMA
secondary_categories:
  - diffusion-flow-matching
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - systems-throughput
step_overhead: moderate
blast_radius: optimizer-loop
symptoms_addressed:
  - late-stage-plateau
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - checkpoint-averaging-wsm
    - edm-and-edm2-preconditioning-power-ema
    - linear-decay-to-zero-and-rsqrt-schedules
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Analyzing and Improving the Training Dynamics of Diffusion Models (EDM2, Karras et al., NVIDIA, 2023)"
    date: "2023-12"
    scale:
      params_total: "ImageNet-512 diffusion models (EDM2-XS to XXL)"
      precision: "bf16/fp32"
    outcome: positive
    metric: "FID_and_ema_tuning_compute"
    delta: "Approximating EMA profiles from saved snapshots allowed tuning after training. Preferred averaging length varied with model size, training duration and guidance strength."
    notes: "Power-function EMA assigns strictly zero weight to random initialization and scales window length proportionally with training progress."
    source_url: "https://arxiv.org/abs/2312.02696"
    locator: "Abstract, Section 4 (Post-Hoc EMA)"
  - source_label: "INTELLECT-5-mini: Automating Pretraining Research"
    date: "2026-12"
    scale:
      params_total: "87B"
      params_active: "3.6B"
      tokens: "3.02T"
      hardware: "1,024 H100s (training)"
    outcome: neutral
    metric: "ema_code_loss_match"
    delta: "First EMA match to Marin Mochi on filtered code at 2.6% of its estimated compute (38.5× observed multiplier)."
    notes: "Cross-model comparison. Prime reports EMA only. The averaging profile, post-hoc reconstruction and isolated EMA gain are unknown."
    source_url: https://www.primeintellect.ai/blog/pretraining-intellect-5-mini
    locator: "At the Pareto frontier of pretraining efficiency → More details on compute multipliers and estimation, Marin Mochi example and Code chart"
assumptions:
  relies_on:
    - "Periodic raw/EMA weight snapshots can be stored to disk/CPU without exhausting storage budget."
    - "A single training run saves at least 2 complementary base EMA profiles (e.g., short + medium `std_rel`) densely enough along the trajectory."
  why_it_stalled: "Standard in diffusion/flow-matching pretraining (`edm-and-edm2-preconditioning-power-ema`), whereas autoregressive LLM runs typically prefer `checkpoint-averaging-wsm` (SWA/WSM) or final cooldown decay-to-zero over maintaining two extra live EMA model copies in HBM."
sources:
  - title: "INTELLECT-5-mini: Automating Pretraining Research"
    url: https://www.primeintellect.ai/blog/pretraining-intellect-5-mini
    kind: blog
  - title: "Analyzing and Improving the Training Dynamics of Diffusion Models"
    url: "https://arxiv.org/abs/2312.02696"
    kind: paper
---

## Mechanism

A power-function average weights training time `s` proportionally to `s**gamma`. After `t` equal-size updates the previous average retains weight `((t-1)/t)**(gamma+1)`. The first update therefore excludes random initialization. Larger `gamma` emphasizes recent steps. For variable batch sizes, use cumulative examples or tokens as the clock.

EDM2 saves snapshots of multiple tracks to approximate other profiles later. For each snapshot at time `T`, the discrete weight on interval `(a, b]` ending by `T` is `(b/T)**(gamma+1) - (a/T)**(gamma+1)` and later intervals have zero weight. Fit the target interval weights by least squares over snapshot profiles, constraining coefficients to sum to one. Check residuals and conditioning before combining tensors in FP32. Sparse snapshots limit attainable profiles.

## Minimal Clean-Room Pseudocode

```python
import torch

@torch.no_grad()
def update_power_ema_track(shadow, model, previous, current, gamma):
    if not 0 <= previous < current or gamma < 0:
        raise ValueError("Use increasing times and nonnegative gamma")
    params = dict(model.named_parameters())
    if previous == 0:
        if shadow:
            raise ValueError("Start a new track with an empty dictionary")
        shadow.update({k: p.detach().float().clone() for k, p in params.items()})
        return
    if params.keys() != shadow.keys():
        raise ValueError("Restore the matching shadow before continuing")
    beta = (previous / current) ** (gamma + 1)
    for k, p in params.items():
        shadow[k].lerp_(p.float(), 1 - beta)
```

## Practitioner Gotchas

**EMA readiness.** Start with an empty dictionary after the first successful optimizer update. Save the clock, exponent and shadow together. Power averaging removes initialization weight but early updates can still be stale. Never swap an untested shadow directly into live evaluation weights. Evaluate a separate copy with matching buffers and check parity against live validation first. For a late cooldown start, reset elapsed time to zero. For a zero-initialized constant-beta EMA use bias correction.

The moderate rating covers unfused per-step updates. Two FP32 tracks add eight bytes per parameter. CPU offload adds transfer cost each refresh. With occasional snapshots use the actual elapsed interval, recognizing that skipped intermediate weights cannot be reconstructed exactly.

## Knobs & Hyperparameters

The continuous profile has relative variance `(gamma+1) / ((gamma+2)**2 * (gamma+3))`. Try `gamma` near 17 and 7 for relative widths near 0.05 and 0.10 respectively. Tune on the intended validation task and guidance strength.

## 100-Step Smoke Test

Verify that step one exactly copies FP32 values without aliasing storage. At `gamma=0` and equal intervals compare the result to the arithmetic mean. Reconstruct a saved profile and check validation against that track.

## When NOT to Use

Skip multiple profiles if memory or transfers dominate step time. Prefer a late checkpoint average when early and late weights belong to different training regimes.
