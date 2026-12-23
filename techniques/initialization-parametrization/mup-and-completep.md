---
id: mup-and-completep
name: Maximal Update Parametrization (μP / μTransfer) & CompleteP
category: initialization-parametrization
modalities:
  - modality-agnostic
era: 2022
summary: "Scales initialization variances, learning rates, and residual multipliers with width (μP) and depth (CompleteP) so optimal hyperparameters tuned on a tiny proxy model transfer zero-shot to billion-parameter runs—with crucial practical caveats around AdamW weight decay."
optimizes:
  - stability
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - muP
  - uTransfer
  - Depth-muP
  - CompleteP
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
step_overhead: zero
blast_radius: optimizer-loop
symptoms_addressed:
  - hp-transfer-failure
  - loss-spike
edges:
  requires: []
  synergizes_with:
    - adamw-decoupled
    - pre-ln-rmsnorm
    - qk-norm
  conflicts_with: []
  evolved_from:
    - xavier-kaiming-gpt2-residual-init
observations:
  - source_label: "Tensor Programs V: μTransfer (Yang et al., Microsoft)"
    date: "2022-03"
    scale:
      params_total: "40M proxy -> 6.7B GPT-3"
      precision: "fp16/bf16"
    outcome: positive
    metric: "zero_shot_hp_transfer"
    delta: "Transferred optimal LR, init scale, and schedules from a 40M proxy directly to 6.7B (7% tuning compute cost), beating standard parametrization baseline"
    notes: "Requires attention scaling 1/d_head (instead of 1/sqrt(d_head)), hidden LR scaling proportional to 1/width_mult, and output head scaling 1/width_mult."
    source_url: "https://arxiv.org/abs/2203.03466"
    locator: "Section 3-5, Table 3, Figure 1"
  - source_label: "Don't be lazy: CompleteP (Dey et al., Cerebras)"
    date: "2025-05"
    scale:
      params_total: "50M, 300M, and 1.5B dense Transformers (non-embedding params)"
      precision: "bf16"
    outcome: positive
    metric: "isoflop_compute_efficiency_and_depth_transfer"
    delta: "Enabled simultaneous width + depth HP transfer without lazy deep layers, achieving 12%-34% compute efficiency gains across deep aspect ratios"
    notes: "Rescales residual branches by 1/L^alpha (alpha=1 with CompleteP LR/WD rules) rather than naive Depth-muP 1/sqrt(L) which can push deep blocks into lazy feature learning."
    source_url: "https://arxiv.org/abs/2505.01618"
    locator: "Section 3-4, Table 1-2"
  - source_label: "Weight Decay May Matter More Than μP in Practice (ICLR 2026)"
    date: "2025-10"
    scale:
      params_total: "width-scaling Transformer sweeps"
      precision: "bf16"
    outcome: mixed
    metric: "lr_transfer_mechanism"
    delta: "Showed μP's geometric alignment assumptions hold mainly early in training; over long horizons, independent AdamW weight decay equilibrium dominates LR transfer across widths"
    notes: "Critical practical gotcha: using standard coupled/non-independent AdamW weight decay breaks clean μP LR transfer!"
    source_url: "https://arxiv.org/abs/2510.19093"
    locator: "Section 3-5"
sources:
  - title: "Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer"
    url: "https://arxiv.org/abs/2203.03466"
    kind: paper
  - title: "Don't be lazy: CompleteP enables compute-efficient deep transformers"
    url: "https://arxiv.org/abs/2505.01618"
    kind: paper
  - title: "Weight Decay may matter more than muP for Learning Rate Transfer in Practice"
    url: "https://arxiv.org/abs/2510.19093"
    kind: paper
---

## Mechanism

Under Standard Parametrization (SP), as hidden width `d` increases, optimal learning rate shifts unpredictably (`O(1/sqrt(d))` to `O(1/d)`) and hidden activations drift into either explosion or kernel/lazy regimes. **μP** scales initialization variance, learning rate, and output/attention multipliers relative to a base width `d_base` (`m_d = d / d_base`) so that per-step feature updates `Δh` remain `Θ(1)` at every layer across all widths:
- **Embeddings / input layer:** init `σ_base`, LR `η_base` (no `1/m_d` scaling).
- **Hidden 2D matrices:** init `σ_base / sqrt(m_d)`, AdamW LR `η_base / m_d`.
- **Unembedding / `lm_head`:** init `0` (or `σ_base / m_d`), output multiplied by `1 / m_d`, AdamW LR `η_base / m_d`.
- **Attention dot product:** scale by `1 / d_head` (instead of `1 / sqrt(d_head)`) when scaling `d_head`.

**CompleteP** extends μP to **depth `L`** (`m_L = L / L_base`), scaling residual additions by `m_L^(-alpha)` alongside depth-aware AdamW LR, `eps`, and independent weight decay rules so deep layers remain in non-lazy feature learning.

## Minimal Clean-Room Pseudocode

```python
# Core μP AdamW parameter-group LR & independent weight decay setup
def build_mup_param_groups(model, base_lr: float, base_wd: float, width_mult: float):
    # Independent WD: scale wd_effective = base_wd (so actual decay per step is lr * wd / lr_scale)
    # In standard PyTorch AdamW, update applies (1 - lr * wd), so to keep decay rate constant across
    # hidden layers whose lr is base_lr / width_mult, multiply wd by width_mult!
    hidden_2d, embed_and_1d = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and "embed" not in name and "lm_head" not in name:
            hidden_2d.append(p)
        else:
            embed_and_1d.append(p)
    return [
        {"params": embed_and_1d, "lr": base_lr, "weight_decay": 0.0},
        {"params": hidden_2d, "lr": base_lr / width_mult, "weight_decay": base_wd * width_mult},
    ]
```

## Hyperparameter Knobs & Safe Defaults

- **Independent Weight Decay trap (most common μP bug!):** Standard PyTorch `AdamW` multiplies weight decay by `lr`. If you divide hidden LR by `m_d` without multiplying `weight_decay` by `m_d`, your effective decay shrinks by `1/m_d` at scale and **breaks LR transfer**!
- **Adam `eps` scaling:** Keep `eps` sufficiently small (`<= 1e-8`, or scale `eps` down with `1/m_d`) so `eps` does not drown out smaller gradient RMS at wide widths.

## 100-Step Smoke Test (The Coordinate Check!)

- Run 10 steps across 3 widths (`d = 256, 512, 1024`) on the same data batch and plot the **mean absolute activation `mean(|h_l|)`** and **mean absolute update `mean(|Δh_l|)`** at every layer (`embed`, `attn`, `mlp`, `logits`). Under valid μP, all 3 width curves **overlap closely**; if any curve diverges with width, a scaling factor or WD rule is broken!

## Tradeoffs, Failure Modes & Scale Behavior

- μP transfers **width** well, not token-horizon (`D`) scaling on its own—as token budgets scale from `10B` to `10T`, optimal peak LR still decays mildly with horizon (`D`), which must be modeled separately or paired with WSD/Step Law.
- When using `muon-optimizer`, its natural spectral-norm scaling (`sqrt(fan_out / fan_in)`) automatically implements a close cousin of μP width scaling for 2D matrices!
