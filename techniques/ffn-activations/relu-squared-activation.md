---
id: relu-squared-activation
name: Squared ReLU (ReLU²) Activation
category: ffn-activations
modalities:
  - text
  - multimodal
era: 2021
summary: "Replaces GELU or 3-matrix SwiGLU with a 2-matrix FFN using max(0, x)^2, inducing high natural activation sparsity (>85%-95% zeros), simpler hardware kernels, and strong iso-FLOP performance across both 124M speedruns and 56B Nemotron-H runs."
optimizes:
  - compute-efficiency
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - ReLU^2
  - Squared ReLU
  - Primer FFN
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off: []
step_overhead: low
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - hybrid-ssm-transformer-interleaving
    - muon-optimizer
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Primer: Searching for Efficient Transformers (So et al., Google, NeurIPS 2021)"
    date: "2021-09"
    scale:
      params_total: "110M-1.9B"
      precision: "bf16"
    outcome: positive
    metric: "training_compute_efficiency"
    delta: "Squared ReLU was the highest-leverage architecture primitive discovered by evolutionary search, consistently outperforming ReLU and GELU at matched compute"
    notes: "Later overshadowed briefly by SwiGLU in 2022-2023 before surging back in 2024-2026 for speedruns and sparse/hybrid models."
    source_url: "https://arxiv.org/abs/2109.08668"
    locator: "Section 3-4, Table 1-2"
  - source_label: "Nemotron-H (NVIDIA)"
    date: "2025-04"
    scale:
      params_total: "8B & 56B hybrid Mamba-2 Transformer"
      tokens: "15T-20T"
      precision: "fp8"
    outcome: positive
    metric: "accuracy_and_sparsity"
    delta: "Adopted 2-matrix ReLU^2 FFNs across 8B and 56B frontier FP8 runs, outperforming SwiGLU on efficiency/accuracy tradeoffs while yielding high natural FFN sparsity"
    notes: "Two larger GEMMs (4d) also achieve higher Tensor Core utilization and cleaner Tensor Parallelism than three smaller (8/3 d) SwiGLU GEMMs."
    source_url: "https://arxiv.org/abs/2504.03624"
    locator: "Section 2.1"
  - source_label: "modded-nanogpt speedrun"
    date: "2024-10"
    scale:
      params_total: "124M"
      tokens: "<1B"
      precision: "bf16/fp8"
    outcome: positive
    metric: "wall_clock_to_3.28_val_loss"
    delta: "Standardized on ReLU^2 over GELU and SwiGLU across all modern speedrun records for both faster kernel execution and lower validation loss"
    notes: "Zero transcendental exp/erf ops (unlike GELU/SiLU) makes ReLU^2 blazingly fast."
    source_url: "https://github.com/KellerJordan/modded-nanogpt"
    locator: "README techniques list"
sources:
  - title: "Primer: Searching for Efficient Transformers for Language Modeling"
    url: "https://arxiv.org/abs/2109.08668"
    kind: paper
  - title: "Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models"
    url: "https://arxiv.org/abs/2504.03624"
    kind: report
  - title: "modded-nanogpt"
    url: "https://github.com/KellerJordan/modded-nanogpt"
    kind: repository
---

## Mechanism

Squared ReLU replaces the MLP nonlinearity with `ReLU(x)^2 = max(0, x)^2` inside a classic **2-matrix** FFN (`W_up: d -> 4d`, `W_down: 4d -> d`). Like `swiglu-and-gated-ffns`, it produces a quadratic positive-regime response (`x^2`), giving sharper feature selectivity than linear ReLU or smooth GELU—while eliminating the third weight matrix (`W_gate`), cutting elementwise transcendental math (`exp` in SiLU/GELU), and inducing `85%–95%` exact zeros in the FFN intermediate vector!

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ReLUSquaredFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.relu(self.w_up(x)).square())
```

## Hyperparameter Knobs & Safe Defaults

- **Hidden width:** `d_ff = 4 * d_model` matches the parameter count and FLOPs of `8/3 * d_model` SwiGLU (`2 × 4d² == 3 × (8/3)d²`).
- **Sparse inference bonus:** High exact zero fraction (`~90%+`) enables massive activation-sparsity pruning/acceleration during downstream serving (e.g., DejaVu / ProSparse / TurboSparse) without post-hoc reluification!

## 100-Step Smoke Test

- Log exact zero fraction `(act == 0).float().mean()` (should start near `0.50` at init and climb cleanly toward `0.80–0.92` during training without collapsing to `1.0` dead neurons) and monitor `max(act)` to ensure quadratic values stay within BF16/FP8 dynamic range.

## Tradeoffs, Failure Modes & Scale Behavior

- **Dead neuron risk at extreme LR:** Unlike GELU/SiLU, ReLU² has strictly zero gradient for `x < 0`; avoid oversized initial bias shifts or un-warmed huge learning rates on step 0 that could kill large fractions of FFN units permanently.
- **FP8 outlier check:** Because `x^2` squares large positive pre-activations, pair with `fp8-blockwise-training` or weight decay when training in low precision.
