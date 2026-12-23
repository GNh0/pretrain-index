---
id: critical-batch-size-and-batch-warmup
name: Critical Batch Size (Gradient Noise Scale) & Batch-Size Warmup
category: schedules-batching
modalities:
  - modality-agnostic
era: 2018
summary: "Measures the Gradient Noise Scale B_simple (Critical Batch Size) beyond which larger batches suffer diminishing returns in tokens-to-loss, and starts pre-training at a smaller batch size before ramping up as B_crit grows during training."
optimizes:
  - compute-efficiency
  - stability
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - Critical Batch Size
  - Gradient Noise Scale
  - Batch Size Warmup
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
  - slow-convergence
  - loss-spike
edges:
  requires: []
  synergizes_with:
    - hyperparameter-scaling-laws-step-law
    - cosine-lr-schedule
    - wsd-schedule
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "An Empirical Model of Large-Batch Training (McCandlish et al., OpenAI)"
    date: "2018-12"
    scale:
      params_total: "LM / Vision / RL workloads"
      precision: "fp32/fp16"
    outcome: positive
    metric: "steps_vs_data_pareto_frontier"
    delta: "Established that the Critical Batch Size B_crit ≈ B_simple = tr(Σ) / ||G||^2 governs the exact tradeoff between wall-clock steps and sample efficiency, AND grows monotonically as training loss decreases"
    notes: "Below B_crit, doubling batch size halves wall-clock steps at nearly zero extra tokens; far above B_crit, extra tokens are wasted on redundant variance reduction."
    source_url: "https://arxiv.org/abs/1812.06162"
    locator: "Section 2-4, Equation 1-4, Figure 1-5"
  - source_label: "The Llama 3 Herd of Models (Production Batch Warmup)"
    date: "2024-07"
    scale:
      params_total: "405B"
      tokens: "15.6T"
      precision: "bf16"
    outcome: positive
    metric: "early_sample_efficiency_and_stability"
    delta: "Ramped global batch size from 4M -> 8M -> 16M tokens during early pre-training to match growing critical batch size and improve stability"
    notes: "Even modded-nanogpt 124M speedruns adopt progressive batch-size scheduling."
    source_url: "https://arxiv.org/abs/2407.21783"
    locator: "Section 3.4.1"
  - source_label: "DeepSeek-V3 Technical Report (Production Batch Warmup)"
    date: "2024-12"
    scale:
      params_total: "671B MoE (37B active)"
      tokens: "14.8T"
      precision: "fp8"
    outcome: positive
    metric: "early_sample_efficiency_and_stability"
    delta: "Ramped batch size from 3,072 -> 15,360 sequences (12.6M -> 63M tokens at 4K seq len) over the first 469B tokens"
    notes: "Gradually increased batch size in parallel with the growing Gradient Noise Scale."
    source_url: "https://arxiv.org/abs/2412.19437"
    locator: "Section 3.1 / 4.2 (Hyper-Parameters)"
sources:
  - title: "An Empirical Model of Large-Batch Training"
    url: "https://arxiv.org/abs/1812.06162"
    kind: paper
  - title: "The Llama 3 Herd of Models"
    url: "https://arxiv.org/abs/2407.21783"
    kind: report
  - title: "DeepSeek-V3 Technical Report"
    url: "https://arxiv.org/abs/2412.19437"
    kind: report
---

## Mechanism

At step 0 of pre-training, gradients are huge and highly correlated across documents (every batch agrees: "predict common tokens like `the` and `,`"), so the **Gradient Noise Scale** `B_simple = Var(g) / ||E[g]||^2` is **tiny**. Using a massive `16M`-token batch on step 1 wastes tokens averaging redundant gradients and slows early convergence! As loss drops and the model learns subtle long-tail facts, gradient variance rises relative to signal—pushing the **Critical Batch Size `B_crit`** upward by `5×–10×` over the course of training.

**Batch-Size Warmup** mirrors `B_crit(t)` directly:
1. Start at `0.25×` of target global batch size (e.g., `4M` tokens instead of `16M`, or `128K` instead of `512K` at small scale) during the first `5%–10%` of tokens.
2. Ramp up smoothly in 2–3 discrete doublings (e.g., `4M → 8M → 16M`) while scaling AdamW LR gently by `~sqrt(B_new / B_old)` (or keeping LR smooth if already near the basin optimum).

## Minimal Clean-Room Pseudocode

```python
import torch

def estimate_gradient_noise_scale(g_small_norm_sq: float, g_big_norm_sq: float, b_small: int, b_big: int) -> float:
    # McCandlish et al. (2018) Appendix A unbiased estimator from comparing 1 micro-batch vs full global batch
    # |G|^2 ≈ (b_big * g_big^2 - b_small * g_small^2) / (b_big - b_small)
    # S     ≈ (g_small^2 - g_big^2) / (1/b_small - 1/b_big)
    g2 = (b_big * g_big_norm_sq - b_small * g_small_norm_sq) / (b_big - b_small)
    s = (g_small_norm_sq - g_big_norm_sq) / (1.0 / b_small - 1.0 / b_big)
    return max(0.0, s / max(g2, 1e-12))  # Estimated B_simple in tokens (if b_small, b_big are in tokens)
```

## Hyperparameter Knobs & Safe Defaults

- **Keep `B_global <= B_crit` (or `~0.5 * B_crit` if data-constrained):** Staying near `0.5–1.0× B_crit` maximizes sample efficiency while preserving cluster parallelism.
- **Scale `beta2` when batch size changes drastically:** If dropping batch size by `4×` on a tiny run, consider raising Adam `beta2` slightly (`0.95 -> 0.98`) to keep the second-moment token horizon consistent.

## 100-Step Smoke Test

- Compute `estimate_gradient_noise_scale` across 10 steps at step 200 and step 2,000: if your configured `B_global` is already `> 3× B_simple` at step 200, cut initial batch size in half (saving tokens and speeding up early loss drop!).

## Tradeoffs, Failure Modes & Scale Behavior

- On fixed-size clusters (`e.g. 16K GPUs`), you cannot shrink `B_global` below `DP_size * seq_len` without leaving GPUs idle—which is why frontier labs either start with fewer micro-batches (`grad_accum = 1`), shorter sequence length (`4K` vs `8K`), or ramp cluster allocation during batch warmup.
