---
id: logit-softcapping
name: Attention & Output Logit Soft-Capping (tanh Bounding)
hardware_backends: [hardware-agnostic, tpu]
category: attention-mechanisms
modalities:
  - text
  - multimodal
era: 2024
summary: "Applies a smooth bound t * tanh(logits / t) to pre-softmax attention scores and/or final vocabulary logits to cap extreme values without hard-clipping gradients, later superseded on attention by QK-Norm due to FlashAttention kernel friction."
optimizes:
  - stability
evidence_tier: T3_production_adopted
aliases:
  - Logit Soft-Capping
  - Gemma 2 Softcap
  - Grok Logit Capping
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: regime-dependent
trades_off:
  - systems-throughput
blast_radius: distributed-kernel
symptoms_addressed:
  - logit-explosion
  - loss-spike
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Gemma 2 Technical Report (Google DeepMind)"
    date: "2024-07"
    scale:
      params_total: "2B / 9B / 27B"
      tokens: "2T-13T"
      precision: "bf16"
    outcome: mixed
    metric: "stability_vs_kernel_compatibility"
    delta: "Attention soft-cap=50.0 and final logit soft-cap=30.0 stabilized training, but attention soft-capping broke stock FlashAttention kernels and added latency"
    notes: "Gemma 3 subsequently replaced attention logit soft-capping with QK-Norm because QK-Norm bounds logits proactively without custom fused attention kernels."
    source_url: "https://arxiv.org/abs/2408.00118"
    locator: "Section 2, Table 1"
  - source_label: "Gemma 3 Technical Report (Google DeepMind)"
    date: "2025-03"
    scale:
      params_total: "1B-27B"
      tokens: "2T-14T"
      precision: "bf16"
    outcome: negative
    metric: "architectural_supersession"
    delta: "Dropped attention logit soft-capping in favor of QK-Norm across all Gemma 3 sizes"
    notes: "High-signal historical lesson: output-head softcapping remains cheap and useful (e.g. modded-nanogpt), whereas attention-score softcapping is generally dominated by QK-Norm on GPUs."
    source_url: "https://arxiv.org/abs/2503.19786"
    locator: "Section 2"
sources:
  - title: "Gemma 2: Improving Open Language Models at a Practical Size"
    url: "https://arxiv.org/abs/2408.00118"
    kind: report
  - title: "Gemma 3 Technical Report"
    url: "https://arxiv.org/abs/2503.19786"
    kind: report
---

## Mechanism

Rather than hard-clamping logits (which zeroes gradients beyond the threshold), soft-capping passes logits through a scaled hyperbolic tangent:

```
logits' = cap * tanh(logits / cap)
```

For `|logits| << cap`, `tanh(x) ≈ x`, leaving normal scores untouched; for large outliers, outputs saturate smoothly in `(-cap, +cap)`. It can be applied in two distinct places with very different systems costs:
1. **Final vocabulary logits** (`cap ≈ 30.0` in Gemma 2, or asymmetric `15–30` in `modded-nanogpt`): cheap elementwise op on `[B, S, V]` that pairs well with FP8 `lm_head` and prevents output softmax overflow.
2. **Pre-softmax attention logits** (`cap ≈ 50.0`): sits inside the `O(S^2)` inner loop of FlashAttention, forcing custom kernel epilogues and extra transcendental `tanh` instructions per tile.

## Minimal Clean-Room Pseudocode

```python
import torch

def softcap(logits: torch.Tensor, cap: float = 30.0) -> torch.Tensor:
    return cap * torch.tanh(logits / cap)
```

## Hyperparameter Knobs & Safe Defaults

- Final vocabulary logits: `cap = 30.0` (Gemma 2) or `15.0–30.0` (speedrun FP8 `lm_head`).
- Attention logits: **prefer `qk-norm` instead** unless targeting TPU/XLA compilers where `tanh` fuses cleanly without FlashAttention kernel regressions.

## 100-Step Smoke Test

- Verify `max(|logits'|) < cap` and check step throughput before/after: final-logit softcapping should add `< 1%` overhead; if attention softcapping forces fallback out of FlashAttention-2/3 into math SDPA, throughput will drop 2–4× immediately.

## Tradeoffs, Failure Modes & Scale Behavior

- **Key practitioner lesson:** Soft-capping on **attention scores** was largely a 2024 TPU-friendly bridge that **Gemma 3 retired in favor of `qk-norm`**. Soft-capping on **final output logits** remains a clean, cheap guardrail (especially with FP8 `lm_head` in `modded-nanogpt`).
