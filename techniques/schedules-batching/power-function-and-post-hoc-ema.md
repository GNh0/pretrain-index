---
id: power-function-and-post-hoc-ema
name: "Power-Function EMA & Post-Hoc EMA Profile Reconstruction (EDM2)"
category: schedules-batching
modalities:
  - modality-agnostic
era: 2023
summary: "Replaces constant-`beta` EMA (which biases toward fixed step counts) with a length-proportional power-function averaging profile giving zero weight to initialization, and saves periodic snapshots of two base EMA tracks so any desired EMA decay length can be synthesized post-hoc via linear combination."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - downstream-inference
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
    delta: "Enabled zero-retraining tuning of arbitrary EMA lengths and decay profiles post-hoc from saved periodic snapshots, revealing strong interactions between optimal EMA length, model size, training duration, and CFG strength"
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

## Problem & Motivation

Standard Exponential Moving Average (EMA) tracks a single fixed decay factor (e.g., `beta = 0.9999`), which has two serious flaws:
1. It is tuned to a **fixed absolute step count**: too slow early on (dragging random initialization weights around!) and too fast late in training.
2. Worse, you **cannot change `beta` after training finishes** — testing whether `beta = 0.999` vs `0.9999` vs `0.99995` works better historically required rerunning the entire multi-thousand-GPU training job from scratch!

**EDM2 Power-Function EMA + Post-Hoc Reconstruction** solves both: replace constant `beta` with a scale-free power-function kernel giving **zero weight to initialization**, and save periodic snapshots of **two** base EMA tracks so you can synthesize *any* desired EMA profile after training completes via a cheap least-squares linear combination.

## Mechanism & Clean-Room Architecture

1. **Power-function EMA:** Instead of a constant decay rate $\beta$, define the EMA mixing coefficient at step $t$ as a function of sharpness exponent $\gamma > 0$: $\beta_t = \left(1 - \frac{1}{t}\right)^{\gamma + 1}$. This gives **exact zero weight to initialization** ($\beta_1 = 0 \implies \hat{\theta}_1 = \theta_1$) and produces a smooth power-function averaging window whose **relative width** $\sigma_{\text{rel}}$ stays proportional to total steps $t$:

$$
\sigma_{\text{rel}}^2 = \frac{\gamma + 1}{(\gamma + 2)^2 (\gamma + 3)} \iff \gamma^3 + 7\gamma^2 + \left(16 - \sigma_{\text{rel}}^{-2}\right)\gamma + \left(12 - \sigma_{\text{rel}}^{-2}\right) = 0
$$

Asymptotically $\sigma_{\text{rel}} \approx 1 / \gamma$ (not $1 / \sqrt{\gamma + 2}$): for example, `sigma_rel = 0.05` gives `gamma ≈ 16.97` and `sigma_rel = 0.10` gives `gamma ≈ 6.94`.
2. **Post-Hoc EMA synthesis:** During training, maintain just **two** power-function EMA tracks in parallel (e.g. `p1` with `std_rel = 0.05` and `p2` with `std_rel = 0.10`) and save lightweight snapshots periodically (e.g., every 1–2% of training). After training completes, solve a tiny linear system `w` on CPU to approximate any target power-function EMA profile `p_target(t)` as a weighted sum $\sum_j w_j \hat{\theta}_j$ of the saved snapshots — **zero GPU retraining required!**

```python
import numpy as np
import torch

def power_ema_beta(step: int, gamma: float) -> float:
    """Power-function EMA decay giving exact zero weight to random initialization at step=1."""
    if step <= 1:
        return 0.0
    return (1.0 - 1.0 / step) ** (gamma + 1.0)

def sigma_rel_to_gamma(sigma_rel: float) -> float:
    """Exact EDM2 cubic solver converting relative window width (e.g. 0.05 -> 16.97, 0.10 -> 6.94) to gamma."""
    t = sigma_rel ** -2
    roots = np.roots([1.0, 7.0, 16.0 - t, 12.0 - t])
    real_roots = roots[np.isreal(roots)].real
    return float(max(0.0, real_roots.max()))

@torch.no_grad()
def update_power_ema_track(ema_params, model_params, step: int, gamma: float):
    beta = power_ema_beta(step, gamma)
    for ep, mp in zip(ema_params, model_params):
        ep.mul_(beta).add_(mp, alpha=1.0 - beta)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Starting at `step = 0` vs `step = 1`:** Use 1-indexed `step >= 1` (`beta = 0.0` on step 1) so random init gets zero weight; a `step = 0` off-by-one causes division-by-zero in `1.0 / step`.
- **VRAM cost of 2 live EMA copies:** Keeping two full EMA parameter copies in FP32 on GPU doubles/triples weight memory! On huge LLMs, keep EMA buffers pinned on **CPU RAM / NVMe** (updated asynchronously every `K` steps) or simply save periodic **raw** checkpoints every few hundred steps (`checkpoint-averaging-wsm`) instead.
- **Exact solver for post-hoc reconstruction:** When synthesizing a target `sigma_rel` from saved snapshots `(step_j, gamma_j)`, fit the combination weights `w` by minimizing the $L_2$ distance between the discrete impulse-response profiles over `t in [0, T]` (matching the EDM2 closed-form matrix solve), rather than guessing weights by hand.
- **Interaction with CFG / LR decay:** In diffusion models, optimal `sigma_rel` shifts dramatically with classifier-free guidance scale (`cfg`); post-hoc EMA lets you sweep `(sigma_rel, cfg)` jointly in minutes after a single training run.

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `sigma_rel` (base tracks) | `0.05` & `0.10` (EDM2 pair) | `0.03 – 0.15` | Two tracks spanning the plausible optimal window let you interpolate smoothly post-hoc. |
| `snapshot_interval` | Every `~1%–2%` of total steps | `500 – 5000` steps | Finer snapshots improve reconstruction fidelity for short target EMA windows. |
| `ema_dtype` | `fp32` (CPU or GPU) | `fp32` | Avoid BF16 EMA accumulation — small `1 - beta` updates suffer severe rounding/weight-sticking! |

## 100-Step Smoke Test

1. At `step = 1`, assert `ema_param == model_param` bit-identically (`beta == 0.0`).
2. Verify `sum_j w_j == 1.0` for your post-hoc least-squares profile weights before averaging real checkpoints.
3. Confirm running in BF16 does not silently freeze EMA weights when `1 - beta < 1e-3` (store EMA weights in FP32!).

## When NOT to Use

- Do **not** keep two extra live FP32 EMA copies on HBM during tightly memory-constrained `70B+` LLM pretraining — use `checkpoint-averaging-wsm` (disk-backed checkpoint soup over the final WSD/cooldown trajectory) instead.
- Avoid post-hoc averaging across abrupt stage transitions (e.g., before and after a drastic architecture or resolution jump) where weights lie in shifted basins.
