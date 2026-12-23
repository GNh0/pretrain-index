---
id: gelu-and-silu-smooth-activations
name: "GELU & SiLU / Swish Smooth Unbounded Activations"
category: ffn-activations
modalities:
  - modality-agnostic
era: 2016
summary: "Smooth, non-monotonic 2-matrix FFN activations—Gaussian Error Linear Unit (x * Phi(x)) and Sigmoid-Weighted Linear Unit (x * sigmoid(beta * x))—that replaced ReLU across the GPT, BERT, and ViT pre-training era before 3-matrix SwiGLU and sparse ReLU^2 became standard."
optimizes:
  - stability
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - GELU
  - SiLU
  - Swish
  - gelu_new
  - gelu_pytorch_tanh
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: regime-dependent
trades_off:
  - compute-efficiency
step_overhead: low
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
    - swiglu-and-gated-ffns
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Gaussian Error Linear Units (GELUs) (Hendrycks & Gimpel, 2016)"
    date: "2016-06"
    scale:
      params_total: "Classic vision & NLP baselines"
      precision: "fp32"
    outcome: positive
    metric: "convergence_vs_relu"
    delta: "Outperformed ReLU and ELU across NLP, vision, and speech classification benchmarks via smooth stochastic-regularization-inspired gating"
    notes: "Later adopted as the default FFN activation in BERT, GPT-2, GPT-3, and ViT."
    source_url: "https://arxiv.org/abs/1606.08415"
    locator: "Sections 2-3"
  - source_label: "Sigmoid-Weighted Linear Units (Elfwing et al., 2017)"
    date: "2017-02"
    scale:
      params_total: "RL neural function approximators"
      precision: "fp32"
    outcome: positive
    metric: "task_reward_vs_relu"
    delta: "Introduced SiLU (x * sigmoid(x)) and its derivative variant dSiLU, improving optimization smoothness over hard ReLU"
    notes: "Independently rediscovered via neural architecture search as Swish (Ramachandran et al., 2017)."
    source_url: "https://arxiv.org/abs/1702.03118"
    locator: "Section 2"
  - source_label: "Searching for Activation Functions (Ramachandran et al., 2017)"
    date: "2017-10"
    scale:
      params_total: "ImageNet CNNs & WMT translation"
      precision: "fp32"
    outcome: positive
    metric: "accuracy_and_bleu"
    delta: "Swish (x * sigmoid(beta * x)) consistently matched or beat ReLU across deep networks and machine translation benchmarks"
    notes: "Later served as the gating non-linearity inside SwiGLU."
    source_url: "https://arxiv.org/abs/1710.05941"
    locator: "Sections 4-5"
assumptions:
  relies_on:
    - "Smooth, non-zero negative curvature prevents dead neurons and eases optimization in shallow-to-medium depth 2-matrix FFNs."
    - "Standard 4d hidden expansion ratio provides sufficient FFN capacity."
  why_it_stalled: "For frontier LLM pre-training, 3-matrix gated SwiGLU/GEGLU improves iso-FLOP perplexity while ReLU^2 offers higher activation sparsity (>85%) and cheaper memory-bandwidth inference."
sources:
  - title: "Gaussian Error Linear Units (GELUs)"
    url: "https://arxiv.org/abs/1606.08415"
    kind: paper
  - title: "Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning"
    url: "https://arxiv.org/abs/1702.03118"
    kind: paper
  - title: "Searching for Activation Functions"
    url: "https://arxiv.org/abs/1710.05941"
    kind: paper
---

## Problem & Motivation

Hard `ReLU(x) = max(0, x)` suffers from two well-known pathologies in deep Transformers: units can become permanently dead when pre-activations stay negative, and the discontinuous derivative at `x = 0` introduces slightly noisier curvature under high-LR adaptive optimization. In 2016–2017, **GELU** and **SiLU / Swish** resolved both issues by multiplying the input `x` by a smooth, monotonic gating probability near `[0, 1]`.

These two activations dominated the 2018–2022 pre-training era (BERT, GPT-2, GPT-3, ViT, DiT, T5-v1) and remain essential today both as clean 2-matrix baselines and as the inner gating non-linearity inside `SwiGLU` (`SiLU(gate) * up`) and `GEGLU` (`GELU(gate) * up`).

## Mechanism & Clean-Room Architecture

Both activations have the unified self-gating form `f(x) = x * g(x)` where `g(x) in (0, 1)` increases smoothly with `x`:

- **GELU (exact):** `x * 0.5 * (1 + erf(x / sqrt(2)))` — weights inputs by their Gaussian CDF probability `Phi(x)`.
- **GELU (tanh approximation, `gelu_new` / `gelu_pytorch_tanh`):** `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))` — faster on legacy hardware where `erf` lacked hardware intrinsics.
- **SiLU / Swish:** `x * sigmoid(beta * x)` — typically with fixed `beta = 1.0` (SiLU / Swish-1); note `GELU(x)` is closely approximated by `x * sigmoid(1.702 * x)`.

Both functions are **smooth**, **non-monotonic** (dipping slightly below zero around `x ≈ -0.75` for GELU and `x ≈ -1.28` for SiLU before asymptotically approaching `0`), and **unbounded above**.

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TwoMatrixSmoothFFN(nn.Module):
    """Classic 2-matrix Transformer FFN using exact/tanh GELU or SiLU."""

    def __init__(self, d_model: int, expansion: int = 4, act: str = "gelu_exact"):
        super().__init__()
        d_ff = d_model * expansion
        self.fc_in = nn.Linear(d_model, d_ff, bias=False)
        self.fc_out = nn.Linear(d_ff, d_model, bias=False)
        self.act = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc_in(x)
        if self.act == "gelu_exact":
            h = F.gelu(h, approximate="none")
        elif self.act == "gelu_tanh":
            h = F.gelu(h, approximate="tanh")
        elif self.act == "silu":
            h = F.silu(h)
        else:
            raise ValueError(f"Unknown activation: {self.act}")
        return self.fc_out(h)


def gelu_tanh_explicit(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))))
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Exact `erf` vs `tanh` approximation mismatch on checkpoint reload:** Mixing `approximate="none"` (`erf`) and `approximate="tanh"` (`gelu_new` / `gelu_pytorch_tanh`, used in GPT-2 and Gemma) creates subtle logit drift that worsens across 30+ layers—especially in zero-shot evals and fine-tuning. Always match the exact variant in config metadata.
- **No natural activation sparsity:** Unlike `relu-squared-activation` (which routinely achieves >85% exact zeros), GELU and SiLU produce dense non-zero outputs almost everywhere, precluding sparse-skip inference acceleration.
- **2-matrix vs 3-matrix parameter matching:** When comparing a 2-matrix GELU/SiLU FFN (`d_ff = 4 * d_model`) against 3-matrix `swiglu-and-gated-ffns`, shrink SwiGLU's hidden dimension to `~8/3 * d_model` (often rounded to a multiple of 128 or 256) so total FFN parameters and FLOPs match.
- **In-place memory traps:** `F.silu(h, inplace=True)` saves peak activation memory only if the pre-activation tensor is not needed by backward; PyTorch autograd still saves `h` for SiLU's backward derivative, so verify memory savings empirically rather than assuming free wins.

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `activation` | `gelu_exact` or `silu` | `gelu_exact`, `gelu_tanh`, `silu` | Choice of CDF vs logistic gate |
| `expansion_ratio` | `4` | `3 – 4` (2-matrix FFN) | Hidden width relative to `d_model` |
| `beta` (Swish) | `1.0` | `1.0` (fixed) or `1.702` (≈ GELU) | Slope of sigmoid gate near origin |
| `bias` | `False` (modern) / `True` (legacy) | False for GPT-Neo/modern baselines | Legacy GPT-2/BERT checkpoints use bias |

## 100-Step Smoke Test

1. Inspect activation histograms at mid-depth layer after 100 steps: confirm smooth negative tail reaching ~`-0.17` (GELU) or ~`-0.28` (SiLU) with no collapsed all-zero channels.
2. Verify gradient norm through `fc_in` matches expectation relative to `fc_out` (smooth non-zero derivative around `x = 0` prevents dead-unit stall).
3. If migrating or exporting weights, assert max absolute difference between training activation kernel and inference runtime kernel is `< 1e-3` in BF16 (exact vs tanh mismatch will exceed `1e-2` in tail logits).

## When NOT to Use

- **Frontier dense or MoE LLM pre-training:** Standard 2-matrix GELU/SiLU generally trails iso-FLOP `swiglu-and-gated-ffns` (and `xielu-trainable-activation` in recent ablations) on perplexity per FLOP.
- **Speedrun / sparse-inference optimization:** When targeting maximum activation sparsity or minimal activation bandwidth, prefer `relu-squared-activation`.
