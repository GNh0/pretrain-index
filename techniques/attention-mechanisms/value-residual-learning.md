---
id: value-residual-learning
name: Value Residual Learning (ResFormer / Value Embeddings)
hardware_backends: [hardware-agnostic, apple-mlx]
category: attention-mechanisms
modalities:
  - text
  - multimodal
era: 2024
summary: "Mixes the first layer's Value tensor (or dedicated token-level value embeddings) directly into every deeper attention layer's Value vectors via learnable per-layer scalars, combating deep over-smoothing and improving parameter and data efficiency."
optimizes: [sample-efficiency]
evidence_tier: T1_replicated_ablation
aliases:
  - ResFormer
  - Value Embeddings
  - SVFormer
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - systems-throughput
step_overhead: moderate
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - muon-optimizer
    - qk-norm
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Value Residual Learning (Zhou et al., ACL 2025)"
    date: "2024-10"
    scale:
      params_total: "80M-1.1B"
      tokens: "20B-100B"
      precision: "bf16"
    outcome: positive
    metric: "parameter_and_data_efficiency"
    delta: "Matched baseline Transformer val loss using ~13%-16% fewer parameters and ~15%-20% fewer training tokens at negligible FLOP overhead"
    notes: "Also introduced SVFormer (sharing v_1 across all layers) to cut KV cache nearly in half with small loss tradeoff."
    source_url: "https://arxiv.org/abs/2410.17897"
    locator: "Section 4, Table 1-2"
  - source_label: "modded-nanogpt speedrun (Keller Jordan et al.)"
    date: "2024-11"
    scale:
      params_total: "124M"
      tokens: "<1B"
      seq_len: 1024
      precision: "bf16"
    outcome: positive
    metric: "wall_clock_to_3.28_val_loss"
    delta: "Core speedrun primitive: mixing v_1 (and later separate gated token value embeddings) into layers accelerated 3.28 FineWeb convergence substantially"
    notes: "Later speedrun iterations replaced/augmented v_1 reuse with dedicated token value embedding tables gated per layer."
    source_url: "https://github.com/KellerJordan/modded-nanogpt"
    locator: "README techniques list"
  - source_label: "TinyStories on an M1 Pro (VincentLi1, MLX 0.33.0)"
    date: "2026-12"
    scale:
      params_total: "9.7M (9,703,708)"
      tokens: "19,273,728 vs 19,697,664"
      seq_len: 512
      precision: "BF16 compute, FP32 master weights"
      hardware: "Apple M1 Pro, 14-core GPU, 16 GB"
    outcome: positive
    metric: "tinystories_val_loss_900s"
    delta: "Adding first-layer value residuals: 1.612072 to 1.584224 (-0.027848 nats/token), throughput 21,413 to 21,885 tokens/s."
    notes: "TinyStories V2 selection cross-entropy after 900 active training seconds. One tuning seed (191), 6,144 tokens/step, 131,072 validation tokens. Added 28 learned sigmoid gates to the 9,703,680-parameter NorMuon baseline, one per head in layers 2-8. Each initially mixed local and first-layer values equally. Throughput dipped transiently in r4 from 135 to 225 s, then recovered. The 2.2% higher token count in r5 cannot be attributed to value residuals alone."
    source_url: "https://github.com/VincentLi1/tinystories-pretrain-index/blob/d5593168bdfc11ca41a7c50c83205edd7748bb64/RESULTS.md"
    locator: "Index-assisted trials, index.r4 vs index.r5 (linked result.json files)"
sources:
  - title: "Value Residual Learning"
    url: "https://arxiv.org/abs/2410.17897"
    kind: paper
  - title: "modded-nanogpt"
    url: "https://github.com/KellerJordan/modded-nanogpt"
    kind: repository
---

## Mechanism

Deeper attention layers can mix their local values with the first layer's values for the same tokens. The example uses a convex mixture with one learned logit per KV head. Independent input and residual scales are another parameterization. A dedicated token-value table is a different source of features and adds `vocab_size * value_width` weights per table.

## Minimal Clean-Room Pseudocode

```python
import torch
from torch import nn

class ValueResidual(nn.Module):
    def __init__(self, kv_heads):
        super().__init__()
        self.logit = nn.Parameter(torch.zeros(1, 1, kv_heads, 1))

    def forward(self, current, first):
        # Both values are [batch, sequence, kv_heads, head_dim].
        if current.ndim != 4 or first.shape != current.shape or current.size(2) != self.logit.size(2):
            raise ValueError("Expected matching KV layouts")
        alpha = self.logit.sigmoid().to(current.dtype)
        return torch.lerp(current, first, alpha)
```

## Practitioner Gotchas

Create one module per deeper layer before optimizer construction. Pass `first` through the same forward graph without detaching, overwriting it or caching it across batches. Mix before repeating KV heads for grouped-query attention and before transposing for PyTorch SDPA. In decoding, cache each layer's mixed values once. Reuse alone does not shrink that cache.

## Hyperparameter Knobs & Safe Defaults

Zero logits give equal mixing. When adapting a trained model try a negative initial logit to favor its existing local path. Keep scalar gates out of matrix optimizers. Budget the retained first-layer activation and its backward path, including transfers across pipeline stages.

## 100-Step Smoke Test

At initialization check the mixture against the arithmetic mean. With distinct inputs, check a downstream loss sends gradients to both value branches and to the gate. Compare cached decoding with full-sequence output.

## When NOT to Use

Avoid cross-stage reuse if activation traffic dominates. Different head layouts, token order or pruning require explicit alignment before mixing.
