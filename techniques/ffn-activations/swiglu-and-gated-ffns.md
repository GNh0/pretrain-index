---
id: swiglu-and-gated-ffns
name: SwiGLU & Gated Linear Unit (GLU) Feed-Forward Networks
category: ffn-activations
modalities:
  - modality-agnostic
era: 2020
summary: "Gates an FFN projection with a SiLU branch. A hidden width near 8/3 times the model width matches the matrix budget of a conventional 4x FFN before rounding."
optimizes:
  - sample-efficiency
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - SwiGLU
  - GEGLU
  - Gated FFN
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: [stability, systems-throughput]
step_overhead: low
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
    - grouped-query-attention
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "GLU Variants Improve Transformer (Shazeer)"
    date: "2020-02"
    scale:
      params_total: "T5-Base (~220M)"
      precision: "fp32/bf16"
    outcome: positive
    metric: "val_perplexity_and_glue_superglue"
    delta: "SwiGLU and GEGLU (with d_ff = 8/3 * d_model for iso-parameter parity vs 4 * d_model ReLU/GELU) consistently outperformed ReLU and GELU across pre-training and downstream benchmarks"
    notes: "Became the universal FFN default in PaLM, Llama 1-3, DeepSeek-V2/V3, Qwen2/3, Gemma 2/3, and OLMo 2."
    source_url: "https://arxiv.org/abs/2002.05202"
    locator: "Section 2-3, Table 1-3"
sources:
  - title: "GLU Variants Improve Transformer"
    url: "https://arxiv.org/abs/2002.05202"
    kind: paper
---

## Mechanism

A bias-free two-matrix FFN of width `4d` has `8d²` parameters. A gated FFN of width `h` has `3dh`. Matching matrix parameters and leading matmul FLOPs therefore requires `h = (8/3) * d` before rounding. Keeping `4d` in the gated version increases FFN matrix parameters by 50%. Activation traffic and nonlinear operations still differ at equal matrix counts.

## Minimal Clean-Room Pseudocode

```python
import torch
from torch import nn
from torch.nn import functional as F

class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, multiple: int = 1):
        super().__init__()
        if min(d_model, multiple) < 1:
            raise ValueError("Expected positive dimensions")
        h = ((8 * d_model + 3 * multiple - 1) // (3 * multiple)) * multiple
        self.gate_up = nn.Linear(d_model, 2 * h, bias=False)
        self.down = nn.Linear(h, d_model, bias=False)

    def forward(self, x: torch.Tensor):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)
```

## Practitioner Gotchas

The packed projection produces two views. Avoid in-place SiLU on a `chunk` result. Check gate/up order when importing weights or partitioning across devices. Each shard needs matching gate and up channels. One input GEMM still writes `2h` activations unless the backend fuses more operations.

## Hyperparameter Knobs & Safe Defaults

Choose `multiple` from local tile and sharding constraints. Report actual `3dh` after rounding, especially on small models. The low rating assumes matched widths and efficient gate execution. Benchmark eager activation traffic and peak memory.

## 100-Step Smoke Test

Compare the packed projection against two separate projections with identical weights. Check gradients to both halves, output shape and the product's peak magnitude before down-projection. Large products can overflow low-precision formats.

## When NOT to Use

Keep a simpler FFN if padding, saved activations or an unfused gate consume the budget without improving held-out loss at matched time.
