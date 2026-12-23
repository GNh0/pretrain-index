---
id: weight-decay-ema-timescale-scaling
name: "Weight Decay Scaling Laws & Rotational Equilibrium (WD-as-EMA Timescale)"
category: schedules-batching
modalities:
  - modality-agnostic
era: 2024
summary: "Unifies decoupled weight decay with optimizer dynamics: Kosson et al. prove WD maintains constant angular update rates ('rotational equilibrium') in normalized layers, Wang & Aitchison show AdamW acts as an EMA whose optimal timescale stays constant in epochs (`τ = B / (η λ D)`), and Bergsma et al. ('Power Lines') fit exact power laws for WD and batch size in `D/N`."
optimizes:
  - stability
  - sample-efficiency
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Rotational Equilibrium
  - WD-as-EMA
  - AdamW Timescale Scaling
  - Power Lines WD Scaling
secondary_categories:
  - scaling-laws
  - training-stability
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
  - hp-transfer-failure
  - late-stage-plateau
  - loss-spike
edges:
  requires:
    - adamw-decoupled
  synergizes_with:
    - mup-and-completep
    - critical-batch-size-and-batch-warmup
    - linear-decay-to-zero-and-rsqrt-schedules
    - fp32-precision-islands-and-wd-masks
  conflicts_with: []
  evolved_from:
    - adamw-decoupled
observations:
  - source_label: "Rotational Equilibrium: How Weight Decay Balances Learning Across Neural Networks (Kosson et al., 2023)"
    date: "2023-05"
    scale:
      params_total: "ResNet, ViT & Transformer models"
    outcome: positive
    metric: "effective_angular_step_size_stability"
    delta: "Proved decoupled WD in scale-invariant normalized layers does not shrink capacity; instead it balances radial growth so weights reach steady-state norm and constant expected angular update rate"
    notes: "Explains why fixed WD causes norm imbalance across layers with different gradient/LR ratios and why removing WD breaks convergence in Pre-LN Transformers."
    source_url: "https://arxiv.org/abs/2305.17212"
    locator: "Abstract, Section 2-4"
  - source_label: "How to set AdamW's weight decay as you scale model and dataset size (Wang & Aitchison, 2024)"
    date: "2024-05"
    scale:
      params_total: "scaling sweeps under muP"
    outcome: positive
    metric: "wd_transfer_across_model_and_data_scale"
    delta: "Interpreted AdamW weights as an EMA of updates with timescale `τ_iter = 1 / (η * λ)`; keeping optimal epoch-scale timescale constant implies WD must DECREASE as dataset size `D` grows and INCREASE as model size `N` grows under muP"
    notes: "Invalidates the common habit of copying fixed `wd = 0.1` blindly across horizon and batch-size sweeps."
    source_url: "https://arxiv.org/abs/2405.13698"
    locator: "Abstract, Section 2-4"
  - source_label: "Power Lines: Scaling Laws for Weight Decay and Batch Size in LLM Pre-training (Bergsma et al., NeurIPS 2025)"
    date: "2025-05"
    scale:
      params_total: "LLM scaling suite on Cerebras CS-3"
    outcome: positive
    metric: "predicted_optimal_wd_and_batch_size"
    delta: "Refined Wang & Aitchison by showing optimal AdamW timescale `τ = B / (η λ D)` follows a strict power law in tokens-per-parameter `D/N`, accurately predicting optimal WD prior to large runs; also derived `B_opt` and `B_crit` power laws in `D`"
    notes: "Empirically validated at scale on Cerebras CS-3."
    source_url: "https://arxiv.org/abs/2505.13738"
    locator: "Abstract, Section 2-5"
  - source_label: "OLMo 2 (AI2, 2025)"
    date: "2025-01"
    scale:
      params_total: "7B-32B"
      tokens: "4T-6T"
    outcome: positive
    metric: "embedding_norm_and_training_stability"
    delta: "Excluding non-scale-invariant embeddings from weight decay (`no_decay_embeddings`) prevented embedding norm collapse and eliminated gradient-norm spikes"
    notes: "Direct production confirmation of rotational-equilibrium theory: WD behaves differently on normalized vs unnormalized layers."
    source_url: "https://arxiv.org/abs/2501.00656"
    locator: "Section 2 (Training Stability)"
assumptions:
  relies_on:
    - "Hidden linear weights sit inside scale-invariant normalized blocks (Pre-LN / RMSNorm)."
    - "Weight decay is properly excluded from non-scale-invariant parameters (RMSNorm/LayerNorm gains, biases, and optionally token embeddings)."
  why_it_stalled: "Practitioners routinely copy `wd = 0.1` from Llama/GPT recipes regardless of `B`, `D`, `N`, or `eta`, silently shifting the EMA forgetting horizon by 10x-100x across experiments."
sources:
  - title: "Rotational Equilibrium: How Weight Decay Balances Learning Across Neural Networks"
    url: "https://arxiv.org/abs/2305.17212"
    kind: paper
  - title: "How to set AdamW's weight decay as you scale model and dataset size"
    url: "https://arxiv.org/abs/2405.13698"
    kind: paper
  - title: "Power Lines: Scaling Laws for Weight Decay and Batch Size in LLM Pre-training"
    url: "https://arxiv.org/abs/2505.13738"
    kind: paper
  - title: "2 OLMo 2 Furious (OLMo 2 Technical Report)"
    url: "https://arxiv.org/abs/2501.00656"
    kind: paper
---

## Problem & Motivation

In modern Pre-LN/RMSNorm Transformers, most 2D weight matrices are **scale-invariant**: multiplying a matrix $W$ by a positive constant leaves layer outputs nearly unchanged! So what does decoupled weight decay (`wd = 0.1`) actually do? It does **not** perform classic L2 capacity regularization.

Instead, three landmark papers revealed the real physics:
1. **Rotational Equilibrium (Kosson et al., 2023):** Every stochastic update adds a roughly orthogonal step vector, which grows $\|W\|$ radially by Pythagoras. Weight decay shrinks $\|W\|$ proportionally until radial growth balances shrinkage — maintaining a steady-state weight norm and **constant effective angular learning rate** $\Delta \theta \propto \sqrt{\eta \lambda}$!
2. **AdamW as an EMA (Wang & Aitchison, 2024):** Unrolling decoupled AdamW shows parameters act like an exponential moving average of recent updates with forgetting timescale $\tau_{\text{iter}} = \frac{1}{\eta \lambda}$ steps (or fraction $\tau = \frac{B}{\eta \lambda D}$ of the total dataset/horizon $D$).
3. **Power Lines (Bergsma et al., 2025):** Optimal $\tau = \frac{B}{\eta \lambda D}$ follows a smooth power law in the overtraining ratio $D/N$ — explaining why blindly copying `wd = 0.1` breaks hyperparameter transfer whenever you double training tokens, batch size, or model width!

## Mechanism & Clean-Room Architecture

Given batch size in tokens $B$, peak learning rate $\eta$, decoupled weight decay $\lambda$, total training tokens $D$, and total optimizer steps $T = D / B$:

- **Iteration-space EMA half-life / timescale:** $\tau_{\text{iter}} = \frac{1}{\eta \lambda}$ steps.
- **Normalized horizon timescale (fraction of the run remembered):** $\tau_{\text{norm}} = \frac{\tau_{\text{iter}}}{T} = \frac{B}{\eta \lambda D}$.

**Actionable scaling rule:** When doubling horizon $D$ (holding $B$ and $\eta$ fixed), **halve $\lambda$** (or follow the fitted Power Lines exponent in $D/N$) so the optimizer doesn't forget early-training structure twice as fast! When doubling batch size $B$ (holding $D$ and $\eta$ fixed), adjust $\lambda$ proportionally so $\tau_{\text{norm}}$ stays matched.

```python
def compute_adamw_timescale_wd(
    target_tau_norm: float,        # fraction of run for EMA timescale (fit on proxy run!)
    batch_tokens: float,           # B (tokens per optimizer step)
    total_tokens: float,           # D (total training tokens)
    peak_lr: float,                # eta
) -> float:
    """Solves tau_norm = B / (eta * wd * D) for decoupled weight decay wd."""
    # Total steps T = D / B; tau_iter = target_tau_norm * T = 1 / (eta * wd)
    total_steps = total_tokens / batch_tokens
    tau_iter = max(target_tau_norm * total_steps, 1.0)
    return 1.0 / (peak_lr * tau_iter)

# Example: proxy run has B=0.5M, D=10B (T=20K), lr=6e-4, optimal wd=0.1
# -> tau_iter = 1 / (6e-4 * 0.1) = 16,667 steps -> tau_norm = 0.833
# Scaling up to D=100B, B=2M (T=50K), lr=3e-4:
# -> wd_scaled = compute_adamw_timescale_wd(0.833, 2e6, 100e9, 3e-4) = 0.08
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Weight-decay collapse on non-scale-invariant embeddings (OLMo 2):** Input token embeddings (`wte`) are **not** followed by a per-row normalization scale on lookup in the same way as linear projections — applying heavy WD drags rare token embeddings toward zero, causing norm collapse and gradient spikes. Exclude embeddings (and all biases / RMSNorm scales) from WD (`fp32-precision-islands-and-wd-masks`).
- **PyTorch vs. custom `lr * wd` coupling:** Verify your optimizer actually implements **decoupled** `w <- w * (1 - lr * wd)`. If someone accidentally passes `weight_decay` into L2-regularized Adam (`g + wd * w`), the timescale math above breaks completely!
- **Under-damped vs. over-damped width transfer (`mup-and-completep`):** Under µP, hidden-layer peak LR scales as $\propto 1/\text{width}$, which *shrinks* $\eta \lambda$ unless $\lambda$ is scaled **up** proportionally with width (`independent WD` scaling: `lr * wd` held constant instead of `wd` held constant!).
- **Long horizon `10T+` token runs:** A fixed `wd = 0.1` that was ideal for a `100B`-token proxy run often over-forgets early progress when stretched `100x` to `10T` tokens — always re-check $\tau_{\text{norm}} = B / (\eta \lambda D)$!

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `tau_norm` (`B / (η λ D)`) | Fit on small proxy sweep (`~0.1 – 1.0` typical) | `0.05 – 2.0` | Adjust mildly downward/upward with `D/N` per Power Lines (`2505.13738`). |
| `independent_wd` (with μP) | Fix `eta * wd` across width | Scale `wd` inversely with `lr` | Keeps rotational equilibrium intact across widths. |
| `no_decay_params` | 1D norms, biases, and **embeddings** (OLMo 2 style) | Mandatory check | Prevents embedding norm collapse and rare-token drift. |

## 100-Step Smoke Test

1. Log `w.norm()` and `update.norm() / w.norm()` (angular step proxy) across hidden 2D matrices for the first few thousand steps: confirm weights stabilize cleanly toward an equilibrium norm rather than collapsing toward `0` or growing linearly without bound.
2. Print `tau_norm = batch_tokens / (peak_lr * wd * total_tokens)` in your experiment config log for **every** sweep — instantly catches silent 5×–20× timescale mismatches when comparing runs of different lengths/batch sizes!

## When NOT to Use

- Do **not** blindly apply rotational-equilibrium WD scaling to **unnormalized** layers (embeddings, biases, final LM heads if un-normed) or constrained Frank-Wolfe optimizers (`scion-norm-constrained-lmo`) where norm constraints are already built into the update rule.
- Re-check assumptions when changing from decoupled AdamW to `cautious-weight-decay` (roughly `~0.5x` effective duty cycle, requiring `~1.5x–2x` nominal `wd`).
