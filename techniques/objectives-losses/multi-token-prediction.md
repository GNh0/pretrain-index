---
id: multi-token-prediction
name: Multi-Token Prediction (MTP) Pre-training Objective
category: objectives-losses
modalities:
  - text
  - multimodal
era: 2024
summary: "Extends next-token cross-entropy to jointly predict multiple future tokens (via parallel heads or DeepSeek-V3's sequential causal MTP modules), densifying training signal, boosting large-scale coding/reasoning benchmarks, and yielding a built-in speculative draft head at inference."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - MTP
  - DeepSeek-V3 MTP
  - Multi-Token Objective
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: large-scale-only
trades_off:
  - systems-throughput
step_overhead: moderate
blast_radius: local-module
symptoms_addressed:
  - val-downstream-mismatch
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - multi-head-latent-attention
    - aux-loss-free-moe-balancing
  conflicts_with:
    - masked-diffusion-lm-pretraining
  evolved_from: []
observations:
  - source_label: "Better & Faster LLMs via Multi-token Prediction (Gloeckle et al., Meta)"
    date: "2024-04"
    scale:
      params_total: "300M -> 13B"
      tokens: "200B-1T"
      precision: "bf16"
    outcome: mixed
    metric: "coding_and_downstream_scaling"
    delta: "Neutral or slightly negative at 300M-1.3B, turning strongly positive at 7B-13B (+12-17% on HumanEval/MBPP with 4-token prediction) plus up to 3x faster self-speculative decoding"
    notes: "Classic scale-inversion example: small-scale proxy runs can falsely reject MTP even though it wins decisively at >=7B."
    source_url: "https://arxiv.org/abs/2404.19737"
    locator: "Section 3-4, Figure 2, Table 1"
  - source_label: "DeepSeek-V3 Technical Report (Sequential MTP)"
    date: "2024-12"
    scale:
      params_total: "15.7B MoE (1.33T tok) & 228.7B MoE (540B tok) -> 671B (14.8T tok)"
      precision: "fp8"
    outcome: positive
    metric: "downstream_benchmarks_and_speculative_acceptance"
    delta: "1-depth sequential MTP improved MMLU, GSM8K, MATH, and HumanEval across both 15.7B and 228.7B controlled ablations; achieved ~85%-90% 2nd-token acceptance for speculative decoding"
    notes: "Replaced Gloeckle's independent parallel heads with a sequential causal chain sharing the main embedding and lm_head, keeping memory overhead small."
    source_url: "https://arxiv.org/abs/2412.19437"
    locator: "Section 2.2, Table 4, Section 4.2"
sources:
  - title: "Better & Faster Large Language Models via Multi-token Prediction"
    url: "https://arxiv.org/abs/2404.19737"
    kind: paper
  - title: "DeepSeek-V3 Technical Report"
    url: "https://arxiv.org/abs/2412.19437"
    kind: report
---

## Mechanism

Standard autoregressive pre-training provides supervision only for `t + 1`, allowing models to over-focus on local token-to-token transitions. **Multi-Token Prediction** trains the shared trunk to predict `t + 1, ..., t + D` simultaneously:
- **Parallel MTP (Gloeckle et al. 2024):** Attaches `D` independent projection heads to the final hidden state `h_t` and computes memory-efficient sequential forward/backward across heads to avoid materializing `D` vocabulary logit tensors simultaneously.
- **Sequential Causal MTP (DeepSeek-V3):** Preserves the exact causal chain at each depth `k` by combining the previous hidden state `h_t^(k-1)` with the ground-truth shifted token embedding `Emb(t + k)` via `RMSNorm -> Linear(2d -> d) -> 1 Transformer Block -> shared lm_head`. During training, `L_total = L_main + (lambda / D) * sum_k L_MTP^k`. At inference, MTP modules can be discarded (zero cost) or kept as an ultra-high-acceptance speculative draft head!

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SequentialMTPModule(nn.Module):
    def __init__(self, d_model: int, transformer_block: nn.Module):
        super().__init__()
        self.norm_h = nn.RMSNorm(d_model)
        self.norm_e = nn.RMSNorm(d_model)
        self.proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.block = transformer_block

    def forward(self, h_prev: torch.Tensor, next_token_emb: torch.Tensor, shared_lm_head: nn.Module):
        # h_prev: [B, S-1, d], next_token_emb: Emb(tokens[:, 1:]) [B, S-1, d]
        fused = self.proj(torch.cat([self.norm_h(h_prev), self.norm_e(next_token_emb)], dim=-1))
        h_mtp = self.block(fused)
        return shared_lm_head(h_mtp), h_mtp
```

## Hyperparameter Knobs & Safe Defaults

- **Prediction depth `D`**: `D = 1` extra future token (predicting `t+1` and `t+2`) captures the majority of DeepSeek-V3's training + speculative benefits at minimal extra FLOPs; `D = 4` (Gloeckle) shines specifically on code generation.
- **Loss weight `lambda` (DeepSeek-V3 schedule):** Start at `lambda = 0.3` for the first ~10T tokens, then lower to `lambda = 0.1` for the final ~4.8T tokens so final optimization prioritizes exact next-token likelihood.

## 100-Step Smoke Test

- Verify **exact target alignment** (`h_prev[:, :-1]` + `Emb(x[:, 1:-1])` predicts `x[:, 2:]`—off-by-one leakage causes MTP loss to collapse instantly to `< 0.1`!). Healthy depth-1 MTP loss starts slightly higher than main CE loss and tracks downward smoothly.

## Tradeoffs, Failure Modes & Scale Behavior

- **Textbook scale-inversion warning:** In Gloeckle et al., `300M–1.3B` models showed *worse* or flat results with 4-token MTP because small trunks lack capacity to encode multi-step futures; benefits emerge reliably around `>= 7B` (or `>= 15B` MoE).
- Adds `~1` extra Transformer block + `1` extra vocabulary CE pass per MTP depth during training (typically `3–8%` training FLOP overhead for `D = 1`).
