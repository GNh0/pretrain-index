---
id: sandwich-ln-and-peri-ln
name: "Sandwich-LN & Peri-LN (Peripheral Sub-Layer Normalization)"
category: residual-normalization
modalities:
  - text
  - vision
  - multimodal
era: 2021
summary: "Places normalization both before AND after each sub-layer transformation inside the residual branch (before summing onto the highway), eliminating Pre-LN's unbounded hidden-state growth and massive-activation spikes without bringing back Post-LN's gradient explosion."
optimizes:
  - stability
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Sandwich-LN
  - Peri-LN
  - Gemma 2 Norm
  - OLMo 2 Post-Sublayer Norm
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
step_overhead: moderate
blast_radius: local-module
symptoms_addressed:
  - loss-spike
  - grad-norm-explosion
  - logit-explosion
  - fp8-fp4-underflow-nan
edges:
  requires:
    - pre-ln-rmsnorm
  synergizes_with:
    - qk-norm
    - zero-centered-rmsnorm
    - fp8-blockwise-training
  conflicts_with:
    - ngpt-hyperspherical-transformer
  evolved_from:
    - post-ln-and-deepnorm
observations:
  - source_label: "CogView: Mastering Text-to-Image Generation via Transformers (Ding et al., 2021)"
    date: "2021-05"
    scale:
      params_total: "4B text-to-image Transformer"
      precision: "fp16"
    outcome: positive
    metric: "fp16_overflow_stability"
    delta: "Coined Sandwich-LN (pre + post sub-layer norm inside residual branch) to eliminate severe FP16 activation overflow spikes in deep multimodal pre-training"
    notes: "Later evolved with RMSNorm for LLM pre-training at 2B-32B+ scale."
    source_url: "https://arxiv.org/abs/2105.13290"
    locator: "Section 2.2 (Sandwich-LN)"
  - source_label: "Gemma 2 Technical Report (2024)"
    date: "2024-08"
    scale:
      params_total: "2B, 9B, 27B"
      precision: "bf16"
    outcome: positive
    metric: "production_adoption"
    delta: "Adopted RMSNorm on both input and output of attention and FFN sub-layers across the entire Gemma 2 family for stable training at scale"
    notes: "Combined with logit soft-capping and interleaved local/global attention."
    source_url: "https://arxiv.org/abs/2408.00118"
    locator: "Section 2 (Architecture)"
  - source_label: "2 OLMo 2 Furious (2025)"
    date: "2025-01"
    scale:
      params_total: "7B, 13B, 32B"
      tokens: "4T-6T"
      precision: "bf16"
    outcome: positive
    metric: "loss_spike_reduction"
    delta: "Moving RMSNorm to wrap sub-layer outputs (post-sublayer norm inside residual branch) alongside QK-Norm sharply reduced loss spikes and allowed higher learning rates"
    notes: "Replaced standard Pre-LN after hitting persistent spikes in OLMo 1/early OLMo 2 runs."
    source_url: "https://arxiv.org/abs/2501.00656"
    locator: "Section 2.1 (Model Architecture & Stability)"
  - source_label: "Peri-LN: Revisiting Normalization Layer in the Transformer Architecture (ICML 2025)"
    date: "2025-02"
    scale:
      params_total: "400M to 3.2B controlled ablations"
      precision: "bf16"
    outcome: positive
    metric: "activation_variance_and_grad_norm"
    delta: "Proved peripheral normalization achieves balanced depth-wise activation growth and stable gradients compared to both Pre-LN (exponential/unbounded growth) and Post-LN (vanishing early gradients)"
    notes: "Formalized the theoretical foundation behind CogView/Gemma 2/OLMo 2 norm placement."
    source_url: "https://arxiv.org/abs/2502.02732"
    locator: "Sections 3-5"
assumptions:
  relies_on:
    - "Unnormalized residual highways are essential for gradient flow, while sub-layer outputs must stay variance-bounded before addition."
    - "Modern fused RMSNorm kernels keep the extra normalization ops cheap (~1-3% wall-clock overhead)."
  why_it_stalled: "Standard Pre-LN sufficed for `< 7B` short-horizon runs; Sandwich/Peri-LN only became mainstream once `10B–32B+` multi-trillion-token runs and FP8 exposed Pre-LN's late-layer variance blowup and massive activations."
sources:
  - title: "CogView: Mastering Text-to-Image Generation via Transformers"
    url: "https://arxiv.org/abs/2105.13290"
    kind: paper
  - title: "Gemma 2: Improving Open Language Models at a Practical Size"
    url: "https://arxiv.org/abs/2408.00118"
    kind: paper
  - title: "2 OLMo 2 Furious"
    url: "https://arxiv.org/abs/2501.00656"
    kind: paper
  - title: "Peri-LN: Revisiting Normalization Layer in the Transformer Architecture"
    url: "https://arxiv.org/abs/2502.02732"
    kind: paper
---

## Problem & Motivation

Standard **Pre-LN** (`x + F(Norm(x))`) solved Post-LN's early gradient explosion by giving backpropagation an unobstructed identity highway. However, it introduced a quieter pathology at depth and scale: because `F(Norm(x))` is completely unnormalized before summing onto `x`, residual stream norms `||x_l||` grow monotonically (often `O(sqrt(L))` to exponential growth in outlier channels), starving deeper layers of relative update leverage ("curse of depth") and triggering abrupt loss spikes at `7B–32B+` or under low precision (FP8/FP16).

**Sandwich-LN / Peri-LN** gets the best of both worlds: it **keeps the clean identity highway** while normalizing each sub-layer's *output* right before it adds back to the residual stream.

## Mechanism & Clean-Room Architecture

Compare the four canonical normalization placements:

- **Post-LN (2017):** `x = Norm(x + F(x))` — norm sits *on* the residual highway (unstable gradients).
- **Pre-LN (2019):** `x = x + F(Norm(x))` — clean highway, unbounded sub-layer output variance.
- **Sandwich-LN / Peri-LN (CogView, Gemma 2, ICML 2025):** `x = x + Norm_post(F(Norm_pre(x)))` — clean highway **plus** bounded inputs AND bounded outputs around every attention and FFN sub-layer.
- **OLMo 2 variant (post-sublayer norm inside branch):** `x = x + Norm_post(F(x))` — drops `pre_norm` inside the branch (note: still relies on `qk-norm` + `final_norm`).

Because `Norm_post` sits **inside** the residual branch, the residual addition itself stays pure identity (`+`), preserving smooth gradient flow all the way to layer 0—while guaranteeing that neither attention nor FFN can inject a 100× activation spike into the stream.

```python
import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(x.dtype) * self.weight


class SandwichPeriLNBlock(nn.Module):
    """Transformer block with peripheral (pre + post sub-layer) RMSNorm."""

    def __init__(self, d_model: int, attn: nn.Module, ffn: nn.Module, eps: float = 1e-6):
        super().__init__()
        self.pre_attn_norm = RMSNorm(d_model, eps)
        self.post_attn_norm = RMSNorm(d_model, eps)
        self.pre_ffn_norm = RMSNorm(d_model, eps)
        self.post_ffn_norm = RMSNorm(d_model, eps)
        self.attn = attn
        self.ffn = ffn

    def forward(self, x: torch.Tensor, **attn_kwargs) -> torch.Tensor:
        # Clean identity residual highway with bounded sub-layer outputs
        x = x + self.post_attn_norm(self.attn(self.pre_attn_norm(x), **attn_kwargs))
        x = x + self.post_ffn_norm(self.ffn(self.pre_ffn_norm(x)))
        return x
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Do NOT confuse OLMo 2's placement with 2017 Post-LN:** OLMo 2 applies `RMSNorm` *inside* the residual branch (`x + Norm(F(x))`), NOT outside (`Norm(x + F(x))`). Putting it outside restores 2017 Post-LN instability.
- **Weight decay on extra norm gains:** Doubling the number of RMSNorm layers doubles the risk of accidentally including `post_*_norm.weight` in decoupled weight decay. Exclude all norm weights—or pair with `zero-centered-rmsnorm` `(1 + w)` initialized at `0`.
- **Memory-bandwidth cost & activation memory:** Adding two extra RMSNorm passes per block launches memory-bound elementwise reductions and stores extra saved tensors for backward unless fused or wrapped with `selective-activation-checkpointing`.
- **Residual init scaling interaction:** Because `Norm_post` rescales the sub-layer output immediately, GPT-2-style `1 / sqrt(2L)` output-projection down-scaling (`W_O`, `W_down`) is partially neutralized in magnitude at step 0 (though it can still help directional variance); watch initial step-0 loss and re-verify optimal LR—Sandwich/Peri-LN often tolerates a higher peak LR than Pre-LN.

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `placement` | `pre + post` (Peri/Sandwich) | Or `post-only` inside branch (OLMo 2) | Bounds sub-layer outputs before residual add |
| `norm_type` | `RMSNorm` | Optionally `(1 + w)` zero-centered | Faster than LayerNorm; fewer reductions |
| `eps` | `1e-6` | `1e-6 – 1e-5` | Prevents div-by-zero on near-zero sub-layer outputs |
| `weight_decay` | `0.0` | Exclude all norm gains | Prevents silent sub-layer damping |

## 100-Step Smoke Test

1. Plot `rms(x_l)` across all layers `0 .. L-1` at step 100 and step 1,000: growth should be smooth and controlled (sub-linear/balanced) rather than blowing up 10–100× in late layers.
2. Verify `post_attn_norm` and `post_ffn_norm` execute **before** the residual `+` add in the forward graph (not wrapping the sum).
3. Check throughput overhead: fused RMSNorm should add `< 2–4%` step time; if `> 8%`, fuse norm+residual via Triton/Liger kernels.

## When NOT to Use

- **Ultra-fast tiny speedruns (`< 300M` params, short horizon):** Extra norm kernels add measurable wall-clock overhead on HBM-bound tiny models that rarely suffer deep residual variance blowup.
- **When replacing norms entirely with `ngpt-hyperspherical-transformer` or `dynamic-tanh-and-derf-norm-free`:** Those paradigms substitute a different bounding geometry across the block.
