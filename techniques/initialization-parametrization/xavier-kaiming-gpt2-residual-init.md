---
id: xavier-kaiming-gpt2-residual-init
name: Variance-Preserving Initialization Lineage (Xavier → Kaiming → GPT-2 Residual Scaling → Zero-Out Init)
category: initialization-parametrization
modalities:
  - modality-agnostic
era: 2010
summary: "Historical progression of neural network weight initialization from fan-in/fan-out variance preservation (Xavier/Kaiming) to depth-scaled residual output projections (1/sqrt(2L) in GPT-2) and zero-initialized output projections used in μP and modern speedruns."
optimizes:
  - stability
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Xavier Init
  - Glorot Init
  - Kaiming He Init
  - GPT-2 Residual Scaling
  - Zero Output Projection Init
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
  - grad-norm-explosion
  - loss-spike
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
    - mup-and-completep
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Understanding the Difficulty of Training Deep Feedforward Neural Networks (Glorot & Bengio, AISTATS 2010)"
    date: "2010-05"
    scale:
      params_total: "Deep MLPs"
      precision: "fp32"
    outcome: positive
    metric: "activation_and_gradient_variance"
    delta: "Prevented exponential vanishing/exploding activations in deep linear/tanh networks by setting Var(W) = 2 / (fan_in + fan_out)"
    notes: "Foundational variance-preservation derivation behind all modern parameterizations."
    source_url: "https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf"
    locator: "Section 4.2, Equation 16"
  - source_label: "Delving Deep into Rectifiers (He et al., ICCV 2015)"
    date: "2015-12"
    scale:
      params_total: "Deep ReLU ResNets/VGG"
      precision: "fp32"
    outcome: positive
    metric: "deep_relu_convergence"
    delta: "Corrected Xavier by 2x (Var(W) = 2 / fan_in) to account for ReLU zeroing half the distribution, enabling 30+ layer networks to converge from scratch"
    notes: "Essential foundation for ReLU/ReLU^2 and SwiGLU initialization theory."
    source_url: "https://arxiv.org/abs/1502.01852"
    locator: "Section 2.2, Equation 10"
  - source_label: "GPT-2 / modded-nanogpt Zero-Init Residual Projections"
    date: "2024-10"
    scale:
      params_total: "124M-1.5B+"
      precision: "bf16"
    outcome: positive
    metric: "early_convergence_and_stability"
    delta: "Scaling residual output projections (W_O, W_down) by 1/sqrt(2*L) (GPT-2) or initializing W_O, W_down, and lm_head strictly to 0.0 (μP / modded-nanogpt) guarantees step-0 identity residual stream and uniform initial logits (loss == ln(V))"
    notes: "Zero-init on W_O/W_down works cleanly because gradients still flow directly into W_O/W_down at step 1, while non-zero W_QKV/W_up break symmetry immediately."
    source_url: "https://github.com/KellerJordan/modded-nanogpt"
    locator: "README techniques list"
sources:
  - title: "Understanding the difficulty of training deep feedforward neural networks"
    url: "https://proceedings.mlr.press/v9/glorot10a/glorot10a.pdf"
    kind: paper
  - title: "Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification"
    url: "https://arxiv.org/abs/1502.01852"
    kind: paper
  - title: "modded-nanogpt"
    url: "https://github.com/KellerJordan/modded-nanogpt"
    kind: repository
---

## Mechanism

Every Transformer residual block adds `2` sub-layer outputs (`Attn` and `FFN`) into the residual stream, so after `L` layers (`2L` additions) an unscaled random initialization causes residual stream variance to explode as `1 + 2L`.
- **Xavier (2010) & Kaiming (2015):** Derived `std ~ 1 / sqrt(fan_in)` (or `sqrt(2 / fan_in)` for ReLU) to keep per-layer forward variance `O(1)`.
- **GPT-2 Residual Scaling (2019):** Initializes standard matrices with `std = 0.02` (or `1 / sqrt(d)`), and scales the residual-writing output projections (`W_O` and `W_down`) by `1 / sqrt(2 * L)` so total variance at layer `L` stays `O(1)`.
- **Zero-Init Residual & Head Projections (`μP` / `modded-nanogpt`, 2022–2026):** Initializes `W_O`, `W_down`, and `lm_head` to **exact zero**. At step 0, every Transformer block is an exact identity mapping and output logits are identically `0`, giving exact step-0 cross-entropy `ln(vocab_size)` with zero initial noise! (Note: NEVER zero-init *both* consecutive matrices `W_up` and `W_down`—only the *second* matrix writing into the residual stream!)

## Minimal Clean-Room Pseudocode

```python
import math
import torch.nn as nn

def init_transformer_weights(model: nn.Module, n_layers: int, d_model: int, zero_out_proj: bool = False):
    base_std = 1.0 / math.sqrt(d_model)  # or fixed 0.02
    res_std = base_std / math.sqrt(2.0 * n_layers)
    for name, p in model.named_parameters():
        if p.ndim < 2:
            continue
        if any(k in name for k in ("w_o", "w_down", "c_proj")):
            if zero_out_proj:
                nn.init.zeros_(p)
            else:
                nn.init.normal_(p, mean=0.0, std=res_std)
        elif "lm_head" in name and zero_out_proj:
            nn.init.zeros_(p)
        else:
            nn.init.normal_(p, mean=0.0, std=base_std)
```

## Hyperparameter Knobs & Safe Defaults

- **Truncated normal (`±2σ` or `±3σ`):** Truncating initial Gaussian draws (used in OLMo 2, Gemma, PaLM) eliminates rare `5σ` initial outlier weights that trigger step-1 spikes.
- **Tied embeddings warning:** If `lm_head` is weight-tied to token embeddings, do **NOT** zero-init `lm_head` (that would zero out the input embeddings and kill all gradients!). Only zero-init an **untied** `lm_head`.

## 100-Step Smoke Test

- Check step-0 training loss: it MUST equal `ln(vocab_size)` within `±0.2` (e.g., `~10.82` for `50K` vocab, `~11.76` for `128K` vocab). If step-0 loss starts at `15–30+`, your `lm_head` or residual initialization variance is way too large!

## Tradeoffs, Failure Modes & Scale Behavior

- Fixed `std = 0.02` (standard in GPT-2/Llama) quietly over-scales activations when `d_model > 4096` (`0.02 > 1/sqrt(4096) = 0.0156`); switching to `1 / sqrt(d_model)` or full `mup-and-completep` prevents silent initialization drift at wide widths.
