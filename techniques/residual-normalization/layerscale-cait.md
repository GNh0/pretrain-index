---
id: layerscale-cait
name: "LayerScale (Per-Channel Diagonal Residual Multipliers)"
category: residual-normalization
modalities:
  - vision
  - multimodal
  - modality-agnostic
era: 2021
summary: "Multiplies each attention and FFN residual branch output by a learnable per-channel diagonal vector gamma initialized to a tiny constant (1e-5 to 0.1), enabling very deep Vision Transformers (24-48+ layers) and DiTs to train stably without divergence."
optimizes:
  - stability
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - LayerScale
  - CaiT LayerScale
scale_regimes:
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off: []
step_overhead: low
blast_radius: local-module
symptoms_addressed:
  - loss-spike
  - grad-norm-explosion
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - qk-norm
  conflicts_with: []
  evolved_from:
    - fixup-rezero-and-smallinit
observations:
  - source_label: "Going Deeper with Image Transformers (CaiT, Touvron et al., 2021)"
    date: "2021-03"
    scale:
      params_total: "Deep ViTs (24 to 48+ layers)"
      precision: "fp16/fp32"
    outcome: positive
    metric: "deep_vit_convergence_and_accuracy"
    delta: "Unlocked stable training and accuracy improvements in deep 24-48+ layer Vision Transformers where vanilla Pre-LN plateaued or diverged"
    notes: "Later adopted widely in DINOv2, ConvNeXt, and related vision/multimodal backbones."
    source_url: "https://arxiv.org/abs/2103.17239"
    locator: "Section 2 (LayerScale)"
assumptions:
  relies_on:
    - "Starting every residual branch near zero prevents early-step variance spikes and lets deeper blocks activate channel-by-channel as training progresses."
    - "Per-channel vectors gamma in R^d offer finer capacity control than single-scalar ReZero."
  why_it_stalled: "In decoder-only LLMs, Pre-LN + GPT-2/muP residual init + Sandwich/Peri-LN + QK-Norm largely replaced LayerScale, though it remains a standard fixture in ViT backbones (e.g., DINOv2, SigLIP-style/ConvNeXt encoders)."
sources:
  - title: "Going Deeper with Image Transformers"
    url: "https://arxiv.org/abs/2103.17239"
    kind: paper
---

## Problem & Motivation

Even with Pre-LN, training deep Vision Transformers (`>= 24` layers) at high learning rates frequently suffers unstable early updates or collapses into weak plateaued representations. Single-scalar zero-initialization (`ReZero` in `fixup-rezero-and-smallinit`) helps depth stability, but forces every feature channel in a block to turn on at the exact same speed.

**LayerScale** (CaiT, 2021) generalizes ReZero to a **per-channel diagonal scaling vector `gamma in R^d`**, initialized to a tiny positive value (`eps`). Every residual branch starts contributing almost nothing (preserving clean signal flow across 48+ layers), then gradually opens individual feature channels as gradients prove them useful.

## Mechanism & Clean-Room Architecture

Wrap every attention and FFN residual branch output in a learned elementwise multiplier:

`x = x + gamma_attn * Attn(Norm(x))`
`x = x + gamma_ffn * FFN(Norm(x))`

where `gamma_attn, gamma_ffn in R^d` are initialized uniformly to `init_values`—typically:
- `0.1` for medium depth (`<= 18` layers)
- `1e-5` for deeper stacks (`18 – 24` layers)
- `1e-6` for ultra-deep stacks (`>= 36` layers)

*(Note: unlike ReZero's `0.0`, initializing to a tiny non-zero `eps` avoids an exact step-0 gradient dead zone for the weights inside `Attn` and `FFN`.)*

```python
import torch
import torch.nn as nn


class LayerScale(nn.Module):
    """Per-channel diagonal residual multiplier (CaiT / DINOv2)."""

    def __init__(self, dim: int, init_values: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), init_values))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma.to(x.dtype)


class ViTBlockWithLayerScale(nn.Module):
    def __init__(self, dim: int, norm1: nn.Module, attn: nn.Module, norm2: nn.Module, ffn: nn.Module, init_values: float = 1e-5):
        super().__init__()
        self.norm1 = norm1
        self.attn = attn
        self.ls1 = LayerScale(dim, init_values)
        self.norm2 = norm2
        self.ffn = ffn
        self.ls2 = LayerScale(dim, init_values)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.ffn(self.norm2(x)))
        return x
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Weight decay MUST be `0.0` on `gamma`:** Leaving `ls1.gamma` and `ls2.gamma` inside the weight-decayed optimizer group actively crushes residual branches back toward `0`, ruining convergence on long schedules.
- **Keep `gamma` in FP32 master parameters:** When `init_values = 1e-5` or `1e-6`, BF16 updates can easily stall or underflow if `gamma` isn't held in FP32 master state.
- **Interaction with `adam` / `muon` step sizes:** Because `gamma` starts at `1e-5`, AdamW moves it by `~lr` per step (jumping from `1e-5` to `1e-3` in just a few steps!), which is actually *why* it trains cleanly—whereas vanilla SGD without adaptive scaling leaves tiny `gamma` frozen too long!
- **FP16/BF16 inference folding:** At deployment time, `gamma` is a pure diagonal multiplier that can be algebraically folded straight into the preceding output projection weights (`W_O` and `W_down`) for **zero inference overhead**.

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `init_values` | `1e-5` (24L+) / `0.1` (12-18L) | `1e-6 – 0.1` | Smaller for deeper stacks / higher LR |
| `weight_decay` | `0.0` | Strictly exclude | Prevents shutting off blocks |
| `master_dtype` | `fp32` | Recommended | Avoids precision stall near `1e-5` |
| `fold_at_inference` | Yes | Multiply into `W_O`/`W_down` rows | Zero runtime serving cost |

## 100-Step Smoke Test

1. Monitor `mean(|gamma|)` and `max(|gamma|)` per layer over the first 100 steps: confirm `gamma` lifts smoothly away from `init_values` (reaching `~1e-2` to `1e-1`) rather than staying pinned or exploding.
2. Verify zero `gamma` parameters appear in the weight-decayed optimizer param group.
3. Confirm inference-folded block output matches unfolded LayerScale output within BF16 tolerance.

## When NOT to Use

- **Modern LLM pre-training with `sandwich-ln-and-peri-ln` + `qk-norm` + `mup-and-completep`:** Those mechanisms already handle depth scaling cleanly; LayerScale can slow very short proxy runs unnecessarily.
- **Exact `0.0` vs tiny `eps`:** Never replace `LayerScale` with `init_values=0.0` unless you specifically want zero step-0 gradients inside the sub-layer (as in AdaLN-Zero / ReZero).
