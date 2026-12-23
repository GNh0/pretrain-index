---
id: multi-head-attention-residuals-mhar
name: "Multi-Head Attention Residuals (MHAR)"
category: residual-normalization
modalities:
  - text
era: 2026
summary: "Splits AttnRes's single depth-routing pseudo-query into H independent per-subspace heads (zero extra parameters), letting different feature subspaces attend to different preceding layers along depth; optimal H=4 or H=8 with fused Triton routing kernels."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - stability
evidence_tier: T2_single_ablation
aliases:
  - MHAR
  - Multi-Head Attention Residuals
  - Delta-AttnRes
secondary_categories: []
scale_regimes:
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - systems-throughput
step_overhead: high-unless-fused
blast_radius: distributed-kernel
symptoms_addressed:
  - late-stage-plateau
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - attention-residuals-attnres
    - hyper-connections-mhc
  conflicts_with: []
  evolved_from:
    - attention-residuals-attnres
observations:
  - source_label: "Multi-Head Attention Residuals (Luo, Cai & Hu, 2026)"
    date: "2026-07"
    scale:
      params_total: "100M, 350M, 1B (from scratch); 8B (Delta-AttnRes mid-training)"
      precision: "bf16"
    outcome: positive
    metric: "val_loss_and_downstream_accuracy"
    delta: "Improved val loss vs standard Transformer at 100M (-0.061), 350M (-0.149), and 1B (-0.140); optimal U-shaped H=4 or H=8 (H=16 gives back gain); Delta-AttnRes 8B mid-training gained +3.2 GSM8K and +3.1 GPQA"
    notes: "Trained from scratch on a deduplicated Nemotron-based anneal corpus (STEM- and code-heavy); fused Triton routing kernels raise throughput from 0.2-0.5x to 0.55-0.88x baseline at near-baseline peak memory."
    source_url: "https://arxiv.org/abs/2607.27230"
    locator: "Abstract, v2 (submitted 2026-07-22, revised 2026-07-31)"
assumptions:
  relies_on:
    - "Different feature subspaces disagree on which earlier layers to read along depth, and this subspace disagreement grows with model width."
    - "Fused Triton routing kernels are necessary to keep depth-softmax overhead near baseline throughput."
  why_it_stalled: "Over-splitting beyond H=8 degrades validation loss, and naive unfused PyTorch depth pooling runs at only 0.2-0.5x baseline throughput."
sources:
  - title: "Multi-Head Attention Residuals"
    url: "https://arxiv.org/abs/2607.27230"
    kind: paper
---

## Mechanism

`attention-residuals-attnres` replaces fixed additive residual connections with learned softmax attention across preceding layers along the depth dimension. However, standard AttnRes uses a **single pseudo-query vector** $w_l \in \mathbb{R}^d$ shared across the entire hidden width, forcing every feature subspace to read the same weighted depth mixture. As model width increases, subspaces increasingly disagree on which earlier layers carry the most useful signal.

**Multi-Head Attention Residuals (MHAR)** reshapes the exact same routing query vector $w_l$ into **$H$ independent per-subspace heads** of dimension $d_h = d / H$:

- Each head $h \in \{1, \dots, H\}$ computes its own dot product against the RMSNormed keys of prior layer/block states inside subspace $h$ and applies its own softmax over depth.
- The resulting depth read is **block-diagonal across hidden channels**, adding **zero extra parameters** and negligible FLOPs compared to single-head AttnRes.
- Setting $H = 1$ recovers standard AttnRes identically.

For existing pretrained checkpoints, **Delta Attention Residuals (Delta-AttnRes)** provides an identity-preserving conversion path suitable for mid-training (demonstrated at `8B`).

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn as nn

class MultiHeadAttnRes(nn.Module):
    """Clean-room MHAR depth-pooling operator (zero extra params vs AttnRes)."""

    def __init__(self, d_model: int, num_heads: int = 8, eps: float = 1e-6):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        # Identical parameter count [d_model] as single-head AttnRes
        self.proj = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, states: list[torch.Tensor]) -> torch.Tensor:
        # states: list of N tensors, each [B, T, d_model]
        v = torch.stack(states, dim=0)  # [N, B, T, d_model]
        N, B, T, D = v.shape
        vh = v.view(N, B, T, self.num_heads, self.head_dim)
        vf = vh.float()
        # Per-head RMSNorm on keys only (leave values unnormalized)
        kh = vf * torch.rsqrt(vf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        qh = self.proj.float().view(self.num_heads, self.head_dim)
        logits = torch.einsum("hd,nbthd->nbth", qh, kh)     # [N, B, T, H]
        alpha = torch.softmax(logits, dim=0).to(v.dtype)   # depth softmax per head
        out = torch.einsum("nbth,nbthd->bthd", alpha, vh)
        return out.reshape(B, T, D)
```

## Hyperparameter Knobs & Safe Defaults

- **Head count (`H`):** U-shaped validation-loss curve with a flat optimum at **`H = 4` or `H = 8`** across `100M–1B` scales (`H = 8` adopted for larger models). Avoid `H = 16`, which consistently gives back part of the gain.
- **Query init:** Zero-initialize `proj` so step 0 starts as uniform depth averaging across all heads.
- **Kernel fusion:** Use fused Triton depth-routing kernels in production to lift training throughput from `0.2–0.5×` (naive PyTorch) to `0.55–0.88×` baseline at near-baseline peak memory.

## 100-Step Smoke Test

- Verify equivalence: set `num_heads = 1` and confirm outputs match single-head `BlockAttnRes` within `1e-6`.
- Monitor per-head depth attention entropy across `H = 8` heads at steps 10 and 100: confirm heads diversify across depth rather than collapsing to identical distributions.
- Profile wall-clock step time vs baseline to verify fused Triton kernels (not eager `torch.stack`) are active.

## Tradeoffs, Failure Modes & Scale Behavior

- **Throughput tax:** Even with fused Triton kernels, MHAR runs at `0.55–0.88×` standard Pre-LN Transformer throughput (a deliberate compute/bandwidth trade for better validation loss `-0.140` at `1B`).
- **Over-splitting penalty:** Pushing `H` too high (`H = 16`) fragments the key-norm dot product into overly noisy subspaces and degrades loss relative to `H = 4–8`.
- **Mid-training retrofitting:** Delta-AttnRes enables converting pretrained dense backbones without destroying initial representations (`+3.2` GSM8K, `+3.1` GPQA at `8B`).
