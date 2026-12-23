---
id: pre-ln-rmsnorm
name: Pre-LN with RMSNorm
category: residual-normalization
modalities:
  - modality-agnostic
era: 2019
summary: "Places Root Mean Square Normalization (dropping mean re-centering) on the input of each Transformer sub-layer rather than after the residual addition, stabilizing gradient flow and reducing normalization overhead."
optimizes:
  - stability
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - RMSNorm
  - Pre-Norm
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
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
    - post-ln-and-deepnorm
observations:
  - source_label: "Root Mean Square Layer Normalization (Zhang & Sennrich)"
    date: "2019-10"
    scale:
      params_total: "65M-210M"
      precision: "fp32/fp16"
    outcome: positive
    metric: "wall_clock_step_time"
    delta: "7% to 64% lower running time vs LayerNorm across the paper's models, with comparable task performance"
    notes: "Removes mean subtraction while preserving re-scaling invariance. The 7% end is RMSNorm on the Transformer (Table 4: 6.9% less time per 1k training steps, comparable BLEU); the 64% end is the partial pRMSNorm variant on the order-embedding model (Table 8: 63.9% less time per 0.1k training steps, vs 40.8% for RMSNorm)."
    source_url: "https://arxiv.org/abs/1910.07467"
    locator: "Abstract; Section 6, Tables 2-4, 6, 8, 10"
  - source_label: "2 OLMo 2 Furious (AllenAI)"
    date: "2025-01"
    scale:
      params_total: "7B-32B"
      tokens: "4T-6T"
      precision: "bf16"
    outcome: mixed
    metric: "grad_norm_stability"
    delta: "Compared with pre-attention normalization, RMSNorm on the attention and MLP outputs together with QK-Norm reduced growth and spikes in the gradient L2 norm (spike score 0.108 to 0.069)"
    notes: "Pre-LN alone does not bound attention logit or deep residual growth at multi-trillion scale."
    source_url: "https://arxiv.org/abs/2501.00656"
    locator: "Section 3.3.2, Figure 7"
sources:
  - title: "Root Mean Square Layer Normalization"
    url: "https://arxiv.org/abs/1910.07467"
    kind: paper
  - title: "2 OLMo 2 Furious"
    url: "https://arxiv.org/abs/2501.00656"
    kind: report
---

## Mechanism

Pre-LN computes `x + F(norm(x))`, preserving an identity gradient path. RMSNorm divides each token by the root of its mean square plus epsilon and applies a learned gain. Omitting mean subtraction reduces arithmetic but leaves common offsets intact.

## Minimal Clean-Room Pseudocode

```python
import torch
from torch import nn

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv * self.weight.float()).to(x.dtype)
```

## Practitioner Gotchas

Cast before squaring to avoid FP16 overflow and accumulate in FP32. Set `eps` explicitly when comparing `nn.RMSNorm` implementations. The eager reference materializes FP32 activations. Check fused forward and backward parity before counting a throughput gain over LayerNorm. A feature-sharded hidden dimension needs a global sum of squares and count.

## Hyperparameter Knobs & Safe Defaults

Use one gain per hidden channel and try `eps=1e-6` or `1e-5`. Keep the gain out of matrix optimizers and typically exclude it from decay. Match any unit-offset convention during checkpoint conversion.

## 100-Step Smoke Test

Compare with `nn.RMSNorm` at matched epsilon and gain. Check finite zero-input gradients and near-unit output RMS when input mean square dominates epsilon and gain is one. Track residual RMS separately through depth.

## When NOT to Use

Preserve LayerNorm when a pretrained block relies on centering. If residual or attention logits keep growing, inspect sublayer placement and Q/K scaling separately. Pre-LN cannot constrain the residual sum by itself.
