---
id: multi-power-law-lr-schedule
name: "Multi-Power Law (MPL) Loss Curve Prediction & Schedule Discovery"
category: schedules-batching
modalities:
  - text
  - modality-agnostic
era: 2025
summary: "Fits an empirical multi-power-law model that predicts step-by-step pretraining loss across arbitrary learning-rate schedules (combining cumulative LR sum with decay-triggered loss-drop terms) from a few base runs, then directly optimizes schedule shape to outperform cosine decay without brute-force sweeps."
optimizes:
  - compute-efficiency
  - sample-efficiency
evidence_tier: T2_single_ablation
aliases:
  - MPL
  - Multi-Power Law
  - Loss Curve Prediction Across LR Schedules
secondary_categories:
  - scaling-laws
scale_regimes:
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off: []
step_overhead: zero
blast_radius: config-only
symptoms_addressed:
  - hp-transfer-failure
  - late-stage-plateau
edges:
  requires: []
  synergizes_with:
    - wsd-schedule
    - linear-decay-to-zero-and-rsqrt-schedules
    - cosine-lr-schedule
  conflicts_with: []
  evolved_from:
    - wsd-schedule
    - chinchilla-isoflop-scaling
observations:
  - source_label: "A Multi-Power Law for Loss Curve Prediction Across Learning Rate Schedules (Luo et al., Tsinghua, 2025)"
    date: "2025-03"
    scale:
      params_total: "LLM pretraining sweeps across constant, cosine, step, and WSD schedules"
      precision: "bf16"
    outcome: positive
    metric: "loss_curve_prediction_error_and_final_loss"
    delta: "Accurately forecasted full step-by-step loss trajectories for unseen LR schedules and horizons from only a few fit runs; optimizing the predicted final loss discovered a WSD-like schedule that slightly beat both cosine and standard WSD"
    notes: "Decomposes loss dynamics into a primary cumulative-LR power law plus additive power-law loss-drop terms triggered whenever LR decays."
    source_url: "https://arxiv.org/abs/2503.12811"
    locator: "Abstract, Section 2-4"
assumptions:
  relies_on:
    - "Data distribution and batch size remain roughly stationary across the fit runs and target schedule (no abrupt mid-run domain jump)."
    - "A handful (3-6) of diverse base runs spanning constant, cosine, and step/WSD decays are collected at the target model architecture/optimizer."
  why_it_stalled: "Recent 2025 scheduling framework; transfer across sudden annealing data-mix shifts (`mid-training-annealing-cooldown`) or radical optimizer changes (AdamW -> Muon) requires refitting the MPL constants."
sources:
  - title: "A Multi-Power Law for Loss Curve Prediction Across Learning Rate Schedules"
    url: "https://arxiv.org/abs/2503.12811"
    kind: paper
---

## Problem & Motivation

Choosing a learning-rate schedule (`cosine-lr-schedule` vs. `wsd-schedule` vs. `linear-decay-to-zero-and-rsqrt-schedules`) normally requires expensive brute-force full-run A/B tests because intermediate validation loss under high LR does **not** predict final post-decay loss. **Multi-Power Law (MPL)** solves this by modeling the entire loss curve $L(t)$ as a closed-form functional of the learning-rate sequence $\{\eta_1, \dots, \eta_t\}$. Once fitted on a few cheap runs, you can evaluate **thousands** of candidate schedule shapes in milliseconds on CPU and optimize the LR schedule directly!

## Mechanism & Clean-Room Architecture

MPL expresses validation loss at step $t$ as the sum of:
1. **Primary progress term:** A power law in the cumulative learning rate $S_t = \sum_{s=1}^{t} \eta_s$, given by $L_0 + A \cdot \big(S_t + S_0\big)^{-\alpha}$.

2. **Decay-triggered drop terms (multi-power law):** Every step $k$ where the learning rate decreases ($\Delta \eta_k = \eta_{k-1} - \eta_k > 0$) kicks off a transient annealing drop governed by how much LR dropped and the rescaled cumulative LR elapsed $\eta_k^{-\gamma} S_k(t)$ where $S_k(t) = \sum_{\tau=k}^{t} \eta_\tau$:

$$
L_{\text{MPL}}(t) = L_0 + A \cdot (S_t + S_0)^{-\alpha} - B \sum_{k=1}^{t} (\eta_{k-1} - \eta_k) \cdot G\!\left(\eta_k^{-\gamma} S_k(t)\right), \qquad G(x) = 1 - (C x + 1)^{-\beta}
$$

Fitting the compact set of scalar parameters $(L_0, A, S_0, \alpha, \dots)$ via nonlinear least squares on a handful of logged `(lr_curve, loss_curve)` traces allows zero-shot prediction of unseen schedules (including variable warmup, decay start, decay duration, and horizon). Minimizing $L_{\text{MPL}}(T)$ w.r.t. $\{\eta_t\}$ discovers a near-optimal schedule closely resembling WSD with a smooth non-linear decay phase.

```python
import numpy as np

def mpl_predict_loss(lr_curve: np.ndarray, params: dict) -> np.ndarray:
    """Clean-room illustrative Multi-Power Law forward model over a discrete LR sequence."""
    # params: L0, A, S0, alpha, B, C, beta, gamma (fit via scipy.optimize.least_squares on 3-6 runs)
    S = np.cumsum(lr_curve)
    base = params["L0"] + params["A"] * np.power(S + params["S0"], -params["alpha"])

    # Positive LR drops triggered at decay steps k <= t
    d_lr = np.zeros_like(lr_curve)
    d_lr[1:] = np.maximum(lr_curve[:-1] - lr_curve[1:], 0.0)
    active = np.nonzero(d_lr > 0.0)[0]

    drop = np.zeros_like(lr_curve)
    for k in active:
        # Cumulative LR S_k(t) = sum_{tau=k}^{t} eta_tau, rescaled by eta_k^(-gamma)
        s_prev = S[k - 1] if k > 0 else 0.0
        elapsed = S[k:] - s_prev
        x = (lr_curve[k] ** (-params["gamma"])) * elapsed
        # Bounded power-law saturation kernel G(x) = 1 - (1 + C * x)^(-beta)
        sat = params["B"] * (1.0 - np.power(1.0 + params["C"] * x, -params["beta"]))
        drop[k:] += d_lr[k] * sat

    return base - drop
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Fit strictly on diverse decay shapes:** Fitting only on constant-LR runs leaves the decay-drop parameters completely unidentifiable (`B = 0`). Include at least one constant run, one early-decay/cosine run, and one late-decay WSD/step-decay run.
- **Data-mix annealing breaks stationarity:** In frontier runs, cooldown simultaneously lowers LR *and* switches to high-quality curated data (`mid-training-annealing-cooldown`). MPL captures only the **LR-induced** drop; fit MPL on a stationary data mix to separate schedule gains from data gains.
- **Warmup exclusion:** Exclude the initial warmup ramp (`lr` rising) from loss-curve fitting residuals so early gradient-instability transients don't skew the power-law exponent $\alpha$.
- **Optimizer coupling:** Refit MPL parameters when changing optimizers (e.g., AdamW -> Muon), weight decay, or critical batch size regime.

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `fit_runs` | `3 – 6` short proxy runs | Constant + Cosine + Step/WSD | Ensure at least 2 distinct decay start times to identify drop saturation. |
| `max_lr_constraint` | Stability-validated peak LR | Fixed from proxy stability sweep | Optimizing unconstrained `L_MPL(T)` pushes peak LR arbitrarily high unless stability-bounded! |
| `loss_eval_cadence` | Every `50 – 200` steps | Dense enough around decay knees | High resolution near decay onset sharpens `C`, `beta`, and `gamma` fits. |

## 100-Step Smoke Test

1. Hold out one complete base run (e.g., a cosine run) during fitting and check RMSE/MAE of `mpl_predict_loss` against its actual held-out loss curve (expect smooth tracking through both plateau and final decay knee).
2. Confirm monotonicity sanity: setting `lr_curve` strictly constant should produce a smooth power-law decay curve with zero artificial dips.
3. Verify any schedule optimizer imposes `0 <= lr_t <= lr_max_stable` so it never proposes exploding step sizes.

## When NOT to Use

- Do **not** optimize LR schedules with MPL without imposing a stability ceiling (`lr_max_stable`) — pure empirical power laws cannot predict catastrophic divergence spikes at excessive LR.
- Skip on one-off small experiments where running a single `wsd-schedule` or `linear-decay-to-zero-and-rsqrt-schedules` already hits near-optimal performance with zero fitting overhead.
