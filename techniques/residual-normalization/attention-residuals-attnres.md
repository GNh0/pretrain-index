---
id: attention-residuals-attnres
name: "Attention Residuals & Block AttnRes (Depth-Wise Softmax Residuals)"
category: residual-normalization
modalities:
  - text
  - multimodal
era: 2026
summary: "Replaces fixed unit-weight residual summation with learned softmax attention across preceding layer outputs along the depth dimension (using a lightweight pseudo-query per layer), mitigating Pre-LN depth dilution and unbounded hidden-state growth."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - stability
evidence_tier: T2_single_ablation
aliases:
  - AttnRes
  - Block AttnRes
  - Attention Residuals
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
step_overhead: high-unless-fused
blast_radius: distributed-kernel
symptoms_addressed:
  - late-stage-plateau
  - loss-spike
  - slow-convergence
edges:
  requires:
    - pre-ln-rmsnorm
  synergizes_with:
    - hyper-connections-mhc
    - qk-norm
    - multi-head-attention-residuals-mhar
  conflicts_with: []
  evolved_from:
    - denseformer-depth-weighted-average
    - pre-ln-rmsnorm
observations:
  - source_label: "Attention Residuals (Moonshot AI, 2026)"
    date: "2026-03"
    scale:
      params_total: "Controlled ablations up to large sparse MoE (48B-class)"
      precision: "bf16"
    outcome: positive
    metric: "val_loss_and_depth_utilization"
    delta: "Improved loss scaling and balanced depth-wise hidden-state magnitudes over standard Pre-LN residuals; Block AttnRes preserved nearly full AttnRes gains while cutting memory/communication from O(Ld) to O(Nd)"
    notes: "Introduces a learnable pseudo-query per sub-layer attending softly across block-accumulated depth states with RMSNorm on keys."
    source_url: "https://arxiv.org/abs/2603.15031"
    locator: "Sections 2-4"
  - source_label: "MoonshotAI/Attention-Residuals official repository"
    date: "2026-03"
    scale:
      params_total: "Open reference implementation"
      precision: "bf16"
    outcome: positive
    metric: "implementation_availability"
    delta: "Published clean reference PyTorch implementation for both Full AttnRes and pipeline-friendly Block AttnRes"
    notes: "Supports caching completed block summaries across pipeline-parallel stages."
    source_url: "https://github.com/MoonshotAI/Attention-Residuals"
    locator: "README / reference code"
  - source_label: "Kimi K3: Open Frontier Intelligence (Moonshot AI, 2026)"
    date: "2026-08"
    scale:
      params_total: "2.8T MoE"
      params_active: "104B"
      seq_len: 1048576
      precision: "bf16"
    outcome: positive
    metric: "frontier_scaling_efficiency"
    delta: "Production-adopted Attention Residuals at 2.8T/104B frontier scale alongside Kimi Delta Attention and Stable LatentMoE (16/896 routed experts), contributing to ~2.5x overall scaling efficiency over Kimi K2"
    notes: "Extends validation well beyond the original 48B-class AttnRes ablations; see multi-head-attention-residuals-mhar for H=4/8 multi-head depth routing."
    source_url: "https://arxiv.org/abs/2607.24653"
    locator: "Abstract, v2 (submitted 2026-07-27, revised 2026-08-07)"
assumptions:
  relies_on:
    - "Layers benefit from dynamically querying *specific* earlier layer representations via softmax rather than receiving an unweighted sum of every prior layer."
    - "Grouping layers into N blocks (Block AttnRes) keeps cross-depth memory/comm small enough for pipeline parallelism."
  why_it_stalled: "Full O(Ld) depth attention inflates activation memory and cross-stage PP communication; Block AttnRes (N << L blocks) removes the main systems blocker."
sources:
  - title: "Attention Residuals"
    url: "https://arxiv.org/abs/2603.15031"
    kind: paper
  - title: "MoonshotAI/Attention-Residuals"
    url: "https://github.com/MoonshotAI/Attention-Residuals"
    kind: repository
  - title: "Kimi K3: Open Frontier Intelligence"
    url: "https://arxiv.org/abs/2607.24653"
    kind: report
---

## Problem & Motivation

In standard Pre-LN Transformers, every layer reads a **fixed, unweighted cumulative sum** `h_l = h_0 + sum_{i < l} f_i(h_i)`. As depth `L` grows, early layer outputs get buried under dozens of additive terms while the residual norm grows unboundedly—forcing deeper layers to emit progressively larger outputs just to move the direction of the stream (dilution / "curse of depth").

`denseformer-depth-weighted-average` replaced unit weights with *static* learned scalars across depth, and `hyper-connections-mhc` widened the residual stream to `n` lanes. **Attention Residuals (AttnRes)** takes the clean dual step: make residual aggregation **input-dependent softmax attention over the depth axis**.

## Mechanism & Clean-Room Architecture

- **Full AttnRes:** Before layer `l`, collect all prior outputs `[h_0, f_1, ..., f_{l-1}]`. Apply `RMSNorm` to each source (acting as keys `K`), dot-product with a **single learnable pseudo-query vector `w_l in R^d`** per sub-layer, run `softmax` across depth, and take the weighted sum of raw values `V`. Because weights are convex (sum to 1) and data-dependent, hidden-state magnitudes stay naturally bounded and each layer selectively pulls the exact earlier representations relevant to the current token!
- **Block AttnRes (production variant):** Storing all `L` layer outputs requires `O(L * B * T * d)` memory and destroys pipeline-parallel locality. Block AttnRes partitions the `L` layers into `N` contiguous blocks (e.g., `N = 8` for a 48–64 layer model): within each block, sub-layer outputs sum into a running `partial_block` tensor; only the `N` finished block summaries (plus embedding `h_0`) are kept as depth-attention keys/values. Memory and PP communication shrink from `O(L)` to `O(N)` while recovering nearly all of Full AttnRes's loss gain.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class BlockAttnRes(nn.Module):
    """Clean-room Block AttnRes depth-pooling operator (executed before each sub-layer)."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.proj = nn.Parameter(torch.zeros(d_model))  # zero-init -> uniform depth avg at step 0
        self.eps = eps

    def _rms_norm(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype)

    def forward(self, blocks: list[torch.Tensor], partial_block: torch.Tensor | None) -> torch.Tensor:
        # blocks: list of completed block summary tensors, each [B, T, d]
        # partial_block: running sum inside current block (or None at start of block)
        candidates = blocks + ([partial_block] if partial_block is not None else [])
        v = torch.stack(candidates, dim=0)            # [N_ctx, B, T, d]
        k = self._rms_norm(v).float()
        logits = torch.einsum("d,nbtd->nbt", self.proj.float(), k)
        alpha = torch.softmax(logits, dim=0).to(v.dtype)
        return torch.einsum("nbt,nbtd->btd", alpha, v)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Zero-initialize `self.proj`:** Zero-initializing the pseudo-query guarantees uniform softmax weights at step 0 across blocks, keeping early gradient norms smooth and avoiding premature collapse onto layer 0 or the latest block. Exclude `self.proj` from decoupled weight decay (or use light decay carefully).
- **Normalize keys *only*, not values:** Apply `RMSNorm` to the depth-attention keys `K` so later layers with larger norms don't dominate attention logits by magnitude alone, while leaving the aggregated values `V` unnormalized so signal scale carries through cleanly.
- **Pipeline-parallel caching:** In PP training, completed block summaries crossing stage boundaries only need to be sent once per block rather than re-transmitting every micro-layer's activation tensor. Using `N = 6–12` blocks matches typical PP stage counts cleanly.
- **Recomputation synergy:** Computing depth-attention logits uses a single `[d]` dot product per candidate block—FLOP cost is negligible, making Block AttnRes strictly memory-bandwidth bound. Fuse the stack/RMSNorm/softmax reduction when scaling past `10B`.

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `num_blocks` (`N`) | `8` | `6 – 12` (roughly `L / 6` to `L / 8`) | Memory/comm vs depth-selection granularity |
| `proj_init` | `zeros` | Zero-init pseudo-query `[d]` | Uniform depth pooling at step 0 |
| `key_norm` | `RMSNorm` (weightless) | Normalize `K` only, not `V` | Prevents norm-driven attention domination |
| `weight_decay` | `0.0` | On `proj` vector | Prevents collapsing softmax back to uniform |

## 100-Step Smoke Test

1. Inspect depth-attention weights `alpha` across all layers at steps 10 and 100: confirm they start uniform at step 0 and begin differentiating smoothly (e.g., mid/late layers attending strongly to both embedding/early blocks and recent blocks).
2. Plot per-layer output RMS across depth: confirm absence of the unbounded late-layer explosion seen in vanilla Pre-LN.
3. Verify peak activation HBM overhead matches `~N` extra `[B, T, d]` tensors (not `L` tensors!).

## When NOT to Use

- **Shallow models (`L <= 12`):** Minimal depth dilution occurs in shallow networks, so extra block buffering and softmax kernels rarely repay their bandwidth cost.
- **Inference engines without fused cross-block buffers:** Holding `N` block summaries across the entire sequence batch adds extra KV-free activation memory during prefill (though minimal during single-token decode).
