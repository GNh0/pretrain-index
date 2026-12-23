---
id: mixture-of-depths-mod
name: "Mixture-of-Depths (MoD) Dynamic Token Skipping"
hardware_backends: [hardware-agnostic, tpu]
category: memory-and-scaling
modalities:
  - text
  - multimodal
era: 2024
summary: "Uses a per-layer top-k router with a fixed static capacity budget so only a chosen fraction of tokens execute self-attention and MLP while remaining tokens skip via the residual highway, preserving static tensor shapes while slashing FLOPs and sampling latency."
optimizes:
  - compute-efficiency
  - systems-throughput
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - MoD
  - Mixture-of-Depths
  - Dynamic Token Skipping
scale_regimes:
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - downstream-inference
blast_radius: local-module
symptoms_addressed:
  - low-mfu
  - oom-activation-memory
edges:
  requires:
    - pre-ln-rmsnorm
  synergizes_with: []
  conflicts_with: []
  evolved_from:
    - expert-choice-routing
observations:
  - source_label: "Mixture-of-Depths (Raposo et al., DeepMind, 2024)"
    date: "2024-04"
    scale:
      params_total: "Transformer LMs (up to ~1.5B-class IsoFLOP)"
      precision: "bf16"
    outcome: positive
    metric: "loss_per_flop_and_sampling_speed"
    delta: "Matched dense Transformer iso-FLOP loss while using far fewer FLOPs per forward pass and accelerating post-training autoregressive sampling (by skipping ~50-87.5% of tokens in alternating layers)"
    notes: "Adopted Expert-Choice-style top-k token selection per layer to keep shapes static; requires an auxiliary causal router predictor for AR decode."
    source_url: "https://arxiv.org/abs/2404.02258"
    locator: "Sections 2-4"
assumptions:
  relies_on:
    - "Not every token needs full attention + FFN computation at every single layer—predictable tokens can coast along the residual stream."
    - "Static per-layer capacity k = C keeps compiled XLA/CUDA tensor shapes perfectly uniform."
  why_it_stalled: "Like `expert-choice-routing`, sequence-wide top-k leaks future tokens during causal training, forcing an auxiliary causal predictor at decode time that risks train/inference mismatch; skipped tokens also complicate paged KV-cache management in production serving engines."
sources:
  - title: "Mixture-of-Depths: Dynamically allocating compute in transformer-based language models"
    url: "https://arxiv.org/abs/2404.02258"
    kind: paper
---

## Problem & Motivation

Dense Transformers spend identical attention + FFN FLOPs on every token at every layer—devoting the same matrix multiplies to trivial filler words as to critical semantic pivots. Skipping tokens dynamically sounds obvious, yet naive variable-length masking destroys static tensor shapes and wastes hardware utilization.

**Mixture-of-Depths (MoD)** borrows the static-capacity trick from `expert-choice-routing`: fix a static token budget `C` per layer (e.g., `C = 12.5%` or `50%` of sequence length `T`), let a tiny linear router score every token, and execute the full Transformer block **only on the top-`C` winning tokens**—every other token glides untouched through the residual connection!

## Mechanism & Clean-Room Architecture

Inside an MoD-enabled block (typically interleaved every other layer so no token gets starved continuously):

1. Compute a single scalar routing logit per token: `r = w_r^T x` (`[B, T]`).
2. Select the top-`C` highest-scoring tokens across the sequence (`idx` of shape `[B, C]`, keeping order sorted so causal masking stays valid!).
3. Gather those `C` tokens into a compact static tensor `x_sel` (`[B, C, d]`).
4. Run full self-attention and MLP **only on `x_sel`** (cutting quadratic attention cost by `(T / C)^2` and FFN cost by `T / C`!).
5. Multiply the block delta by the router weight `gate = sigmoid(r[idx])` (so router `w_r` receives direct gradients!) and `scatter_add` back onto the original residual tensor `x`.

Because the skipped tokens **never enter that layer's self-attention**, they don't even write KV-cache entries for that layer—slashing KV cache footprint alongside FLOPs!

```python
import torch
import torch.nn as nn


class MoDBlock(nn.Module):
    """Reference Mixture-of-Depths block using static top-C token selection."""

    def __init__(self, d_model: int, block: nn.Module, capacity_ratio: float = 0.25):
        super().__init__()
        self.capacity_ratio = capacity_ratio
        self.router = nn.Linear(d_model, 1, bias=False)
        self.block = block  # wraps Attn + FFN delta (returns residual delta, or wrap cleanly)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        cap = max(1, int(t * self.capacity_ratio))
        logits = self.router(x).squeeze(-1).float()          # [B, T]
        _, topk_idx = torch.topk(logits, k=cap, dim=-1)      # [B, C]
        # Sort selected positions chronologically to preserve causal attention order
        topk_idx, _ = torch.sort(topk_idx, dim=-1)

        gather_idx = topk_idx.unsqueeze(-1).expand(-1, -1, d)
        x_sel = x.gather(1, gather_idx)                      # [B, C, d]
        w_sel = torch.sigmoid(logits.gather(1, topk_idx)).unsqueeze(-1).to(x.dtype)

        # Execute full block ONLY on the C selected tokens
        delta_sel = self.block(x_sel) * w_sel
        out = x.clone()
        out.scatter_add_(1, gather_idx, delta_sel)
        return out, logits
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **CRITICAL: Causal future-token leakage in `topk(dim=-1)`.** Just like `expert-choice-routing`, knowing whether token `t` lands in the sequence's top-`C` peeks at logits of future tokens `t' > t`. To make autoregressive decoding work, the paper trains an **auxiliary binary causal predictor** (BCE loss matching the top-`C` labels, detached from `x` or via a small MLP) so at decode time each token decides independently whether to enter the block—introduce a clean train/decode parity test early!
- **Always sort `topk_idx` chronologically before causal attention:** `torch.topk` returns indices sorted by *score*, NOT token position! Skipping `torch.sort(topk_idx)` breaks positional ordering and causal masking silently.
- **Keep original `position_ids` when using RoPE:** Passing compacted `[B, C, d]` tensors into standard RoPE without forwarding `position_ids = topk_idx` assigns consecutive fake positions `0, 1, ..., C-1` instead of true sequence offsets!
- **Residual delta vs full block return:** Notice `w_sel` must multiply *only the residual delta* `F(x_sel)`, NOT the identity `x_sel` inside `x_sel + F(x_sel)`. If your `block` returns `x + delta`, compute `delta = block(x_sel) - x_sel` before multiplying by `w_sel`.
- **Interleave MoD with standard dense layers:** Applying MoD to every layer consecutively lets tokens skip too many consecutive blocks and hurts perplexity; DeepMind found alternating `[Dense, MoD, Dense, MoD]` works much more reliably.

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `capacity_ratio` | `0.125 – 0.5` | Interleaved every 2nd layer | Fraction of tokens processed per MoD block |
| `aux_causal_predictor` | Binary cross-entropy head | Detached input or tiny MLP | Enables causal token-by-token decoding |
| `preserve_pos_ids` | Mandatory | Forward `topk_idx` to RoPE | Prevents corrupted relative distances |
| `layer_pattern` | Alternating Dense / MoD | Every 2nd layer | Prevents consecutive token starvation |

## 100-Step Smoke Test

1. Assert `topk_idx` is strictly monotonically increasing per batch row before entering attention.
2. Verify RoPE `position_ids` match `topk_idx` (NOT `torch.arange(cap)`).
3. Test decode-time causal predictor accuracy/F1 against true training `topk` labels (should rapidly climb >90%—if stuck near chance, train-inference gap will tank generation!).

## When NOT to Use

- **Production autoregressive serving without custom ragged KV caches:** Dynamic per-token skipping creates uneven layer-specific KV cache lengths across sequences in a batch, complicating vLLM/SGLang-style paged attention.
- **When standard `fine-grained-and-shared-experts-moe` meets your FLOP budget:** Sparse FFN MoE keeps causality exact and KV-cache structure 100% standard.
