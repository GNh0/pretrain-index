---
id: ngpt-hyperspherical-transformer
name: "nGPT (Normalized Transformer on the Hypersphere)"
category: residual-normalization
modalities:
  - text
  - modality-agnostic
era: 2024
summary: "Constrains all token embeddings, residual hidden states, and projection matrix rows/columns to unit L2 norm on a hypersphere, replacing additive residuals with spherical linear interpolation (SLERP) controlled by learned eigen-learning-rates to reach equal loss in 4x-20x fewer steps."
optimizes:
  - sample-efficiency
  - stability
evidence_tier: T2_single_ablation
aliases:
  - nGPT
  - Normalized Transformer
  - Hyperspherical Transformer
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: untested-at-scale
trades_off:
  - systems-throughput
step_overhead: moderate
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
  - loss-spike
  - logit-explosion
edges:
  requires: []
  synergizes_with: []
  conflicts_with:
    - dynamic-tanh-and-derf-norm-free
    - sandwich-ln-and-peri-ln
  evolved_from:
    - pre-ln-rmsnorm
observations:
  - source_label: "nGPT: Normalized Transformer with Representation Learning on the Hypersphere (Loshchilov et al., 2024)"
    date: "2024-10"
    scale:
      params_total: "0.5B and 1B decoder-only LLMs"
      seq_len: "1024 to 4096 (up to 8192)"
      precision: "bf16"
    outcome: positive
    metric: "steps_to_target_loss"
    delta: "Converged in 4x to 20x fewer training steps to reach identical validation loss compared to standard GPT baselines depending on sequence length, with zero LayerNorm/RMSNorm affine gains or weight decay needed"
    notes: "Per-step wall-clock overhead is substantially higher (~60% slower at 8k and ~80% slower at 4k context without custom fused kernels, Appendix A.4) due to frequent vector and matrix normalizations, so net wall-clock speedup narrows unless fused."
    source_url: "https://arxiv.org/abs/2410.01131"
    locator: "Sections 2-4"
assumptions:
  relies_on:
    - "Constrained optimization on the unit hypersphere removes radial magnitude drift, eliminating weight decay, LayerNorm gains, and warmup heuristics."
    - "Fused CUDA/Triton kernels absorb the per-step L2 normalization and weight re-normalization overhead."
  why_it_stalled: "Unfused nGPT incurs 60-80% step-time overhead from constant hidden-state and weight-matrix L2 projections, eroding step-efficiency wins at large scale unless paired with dedicated custom kernels and hypersphere-aware sharded optimizers (FSDP)."
sources:
  - title: "nGPT: Normalized Transformer with Representation Learning on the Hypersphere"
    url: "https://arxiv.org/abs/2410.01131"
    kind: paper
---

## Problem & Motivation

In standard Transformers, embedding vectors, residual streams, and linear weights drift freely in Euclidean magnitude throughout training—creating attention logit explosion, massive outlier activations, delicate LR/WD coupling (`rotational-equilibrium`), and unstable norm growth across depth.

**nGPT** takes a radical geometric stance: **keep every vector and weight slice on the unit hypersphere `||v||_2 = 1` at all times**. Every attention dot product becomes a bounded cosine similarity, every residual step becomes a spherical geodesic interpolation, and **weight decay + LayerNorm/RMSNorm affine parameters disappear completely**.

## Mechanism & Clean-Room Architecture

Four core rules define an nGPT block:

1. **Unit-norm matrices & embeddings:** After *every* optimizer step, project every matrix row/column (embedding dimension) back to unit L2 norm `||w||_2 = 1`. Weight decay is strictly `0.0`.
2. **Spherical residual updates (SLERP/LERP + norm):** Replace `h = h + F(h)` with:
   `h = Norm( h + alpha * (Norm(F(h)) - h) )`
   where `alpha` is a learnable per-dimension **eigen-learning-rate vector** (`alpha_A` for attention, `alpha_M` for MLP), typically initialized small (e.g., `0.05`).
3. **Scaled QK cosine attention & SwiGLU scaling:** Apply unit norm to `Q` and `K`, multiply logits by a learned per-dimension scaling vector `s_qk` (initialized around `1.0` with effective scale factor `sqrt(d_head)`). Similarly introduce learned scaling vectors `s_u`, `s_v` inside SwiGLU and `s_z` before the final `lm_head` softmax (`s_z * (W_out @ Norm(h))`).
4. **Decoupled scaling parameterization (`s_init` vs `s_scale`):** Store each scaling parameter scaled by `s_init / s_scale` so AdamW's adaptive step size matches the true desired parameter update speed without blowing up or stalling.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


def l2_norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    return F.normalize(x.float(), p=2, dim=dim, eps=eps).to(x.dtype)


class ScaledParam(nn.Module):
    """nGPT reparameterized scaling vector decoupling effective init from Adam step size."""

    def __init__(self, shape, init_val: float, base_scale: float):
        super().__init__()
        self.base_scale = base_scale
        self.mult = init_val / base_scale
        self.param = nn.Parameter(torch.full(shape, base_scale))

    def value(self) -> torch.Tensor:
        return self.param * self.mult


class nGPTResidualUpdate(nn.Module):
    """Geodesic-like interpolation on the unit hypersphere."""

    def __init__(self, d_model: int, alpha_init: float = 0.05):
        super().__init__()
        base_scale = d_model ** -0.5
        self.alpha = ScaledParam((d_model,), init_val=alpha_init, base_scale=base_scale)

    def forward(self, h: torch.Tensor, sublayer_out: torch.Tensor) -> torch.Tensor:
        h_branch = l2_norm(sublayer_out)
        step = torch.abs(self.alpha.value()).to(h.dtype)
        return l2_norm(h + step * (h_branch - h))


@torch.no_grad()
def normalize_ngpt_weights_(model: nn.Module, embed_dim_map: dict[str, int]):
    """Call AFTER optimizer.step() to project weights back onto the unit hypersphere."""
    for name, param in model.named_parameters():
        if name in embed_dim_map:
            dim = embed_dim_map[name]
            param.copy_(l2_norm(param, dim=dim))
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **High per-step wall-clock overhead without custom kernels:** Naively adding L2 normalizations on every residual update, Q/K, and every weight matrix after `optimizer.step()` frequently makes each step **60% slower at `8k` context and 80% slower at `4k` context** (`arXiv:2410.01131`, Appendix A.4) than a fused RMSNorm Transformer! Always fuse `h + alpha * (Norm(branch) - h)` and measure wall-clock tokens/sec—not just step count—when comparing against baselines.
- **Weight re-normalization under FSDP/ZeRO:** Sharding matrices along the embedding dimension breaks naive local `param.norm(dim=...)` unless you shard perpendicular to the normalized axis or run an `all_reduce` norm check inside the optimizer hook.
- **Forgetting `ScaledParam` reparameterization ruins convergence:** Storing raw `s_qk` at `sqrt(d_head)` or `alpha` at `0.05` directly breaks AdamW's uniform effective step scale across layers and dimensions—use the `init_val / base_scale` factor specified in the paper.
- **No weight decay, no warmup, zero LayerNorms:** Leaving standard AdamW `weight_decay=0.1` enabled actively fights the unit-norm projection on every step. Set `weight_decay = 0.0` for all parameters.
- **Logit scale `s_z` is mandatory:** Because `||W_out[i]|| = 1` and `||h|| = 1`, raw logits lie strictly in `[-1, 1]`, which makes cross-entropy softmax far too flat to learn sharp distributions without the learned `s_z` multiplier!

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `alpha_init` | `0.05` | `1 / n_layers` scale | Initial spherical residual interpolation step |
| `s_qk_init` | `1.0` | Effective scale `sqrt(d_head)` | Attention cosine temperature |
| `s_z_init` | `1.0` | Learned per-vocab scaling | Un-flattens unit-sphere LM logits |
| `weight_decay` | `0.0` | Strictly zero | Unit-sphere projection replaces WD |
| `lr_warmup` | Minimal / `0` steps | Unit norms stabilize step 0 | Often works with little or no warmup |

## 100-Step Smoke Test

1. Immediately after `optimizer.step()`, assert `abs(w.norm(dim=embed_dim) - 1.0).max() < 1e-3` across all linear weights and embeddings.
2. Verify `h` residual RMS equals `1.0 / sqrt(d_model)` (unit L2 norm!) after every block—if norm drifts away from `1.0`, a missing `l2_norm` call broke the invariant.
3. Confirm final logits are **not** clipped to `[-1, 1]` (confirming `s_z` is active and receiving healthy gradients).
4. Compare **wall-clock seconds** (not just steps!) to hit a fixed loss target against standard `pre-ln-rmsnorm` + `qk-norm` before scaling up.

## When NOT to Use

- **Memory/comm-bound FSDP runs without fused hypersphere kernels:** Post-step matrix normalization adds kernel and potential collective overhead that can neutralize step-count savings.
- **Fine-tuning existing Euclidean pretrained checkpoints:** Converting a pretrained standard Transformer to nGPT requires careful re-scaling and adaptation steps.
