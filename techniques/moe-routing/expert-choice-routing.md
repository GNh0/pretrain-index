---
id: expert-choice-routing
name: "Expert Choice Routing"
hardware_backends: [hardware-agnostic, tpu]
category: moe-routing
modalities:
  - text
  - vision
  - multimodal
era: 2022
summary: "Inverts token-choice MoE routing so each expert selects its top-k tokens across the batch, guaranteeing exact load balance by construction and allowing variable compute per token without any auxiliary load-balancing loss."
optimizes:
  - systems-throughput
  - compute-efficiency
  - sample-efficiency
evidence_tier: T2_single_ablation
aliases:
  - Expert Choice
  - EC-MoE
scale_regimes:
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - downstream-inference
blast_radius: local-module
symptoms_addressed:
  - moe-router-collapse
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - moe-router-z-loss
  conflicts_with:
    - aux-loss-free-moe-balancing
    - moe-aux-load-balance-loss
  evolved_from:
    - moe-aux-load-balance-loss
observations:
  - source_label: "Mixture-of-Experts with Expert Choice Routing (Zhou et al., 2022)"
    date: "2022-02"
    scale:
      params_total: "8B/64E MoE (encoder-decoder & LM)"
      precision: "bf16"
    outcome: positive
    metric: "training_convergence_and_balance"
    delta: "Achieved perfect static load balance with zero auxiliary balance loss, converging faster (~2x fewer steps) and improving downstream GLUE/SuperGLUE over Switch/GShard token-choice routing"
    notes: "Allows heterogeneous token allocation where hard tokens are selected by multiple experts while trivial tokens may receive zero experts."
    source_url: "https://arxiv.org/abs/2202.09368"
    locator: "Sections 3-4"
assumptions:
  relies_on:
    - "The router can score and compare all tokens in the batch/sequence simultaneously (true in bidirectional encoders and full-batch training)."
    - "Dropping some unchosen easy tokens to the residual highway does not harm downstream accuracy."
  why_it_stalled: "Standard batch-level Expert Choice leaks future token information during causal autoregressive training—breaking train/decode equivalence—so causal frontier LLMs overwhelmingly reverted to token-choice routing with aux-loss-free bias or global-batch balancing."
sources:
  - title: "Mixture-of-Experts with Expert Choice Routing"
    url: "https://arxiv.org/abs/2202.09368"
    kind: paper
---

## Problem & Motivation

In standard **token-choice** MoE routing (`top-k` over experts for each token), load imbalance is unavoidable: some experts become overloaded while others starve, forcing practitioners to pick fragile auxiliary loss weights or capacity factors that silently drop overflow tokens.

**Expert Choice (EC)** flips the transpose of the affinity matrix: instead of each token choosing its top-`k` experts, **each expert chooses its top-`C` tokens** from the batch. Every expert now receives *exactly* `C` tokens by construction—zero load imbalance, zero wasted padding, zero auxiliary balance loss—while hard tokens can naturally attract multiple experts and easy tokens can be skipped entirely.

## Mechanism & Clean-Room Architecture

Given token representations `X` of shape `[T, d]` and router matrix `W_r` of shape `[d, E]`:

1. Compute the token-to-expert affinity matrix `S = softmax(X @ W_r, dim=-1)` of shape `[T, E]` (normalized across experts per token).
2. Transpose to `S^T` of shape `[E, T]`.
3. Define fixed per-expert buffer capacity `C = int(capacity_factor * T / E)`.
4. Each expert selects its top-`C` tokens along the token axis: `G, I = torch.topk(S^T, k=C, dim=-1)`.
5. Dispatch the gathered `[E, C, d]` batch directly into a perfectly balanced dense batched GEMM (`einsum` / `bmm`), multiply by `G`, and `scatter_add` outputs back onto the original token positions.

Because every expert shape is statically `[E, C, d]`, hardware utilization on both TPUs (XLA) and GPUs hits near-peak static-shape Tensor Core efficiency with zero ragged padding.

```python
import torch
import torch.nn as nn


class ExpertChoiceMoE(nn.Module):
    """Non-causal batch-level Expert Choice MoE layer."""

    def __init__(self, d_model: int, d_ff: int, n_experts: int = 16, capacity_factor: float = 2.0):
        super().__init__()
        self.n_experts = n_experts
        self.capacity_factor = capacity_factor
        self.router = nn.Linear(d_model, n_experts, bias=False)
        self.w_up = nn.Parameter(torch.randn(n_experts, d_model, d_ff) * (d_model ** -0.5))
        self.w_down = nn.Parameter(torch.randn(n_experts, d_ff, d_model) * (d_ff ** -0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        t, d = x.reshape(-1, orig_shape[-1]).shape
        flat_x = x.reshape(t, d)

        cap = max(1, int(self.capacity_factor * t / self.n_experts))
        cap = min(cap, t)

        scores = torch.softmax(self.router(flat_x).float(), dim=-1)  # [T, E]
        # Each expert picks its top-`cap` tokens across the batch
        gating, indices = torch.topk(scores.transpose(0, 1), k=cap, dim=-1)  # [E, C]

        # Gather [E, C, d] — perfectly balanced static shape
        x_in = flat_x[indices]
        h = torch.nn.functional.gelu(torch.bmm(x_in, self.w_up))
        y = torch.bmm(h, self.w_down) * gating.unsqueeze(-1).to(flat_x.dtype)

        # Scatter-add back to [T, d] (easy tokens may receive 0 updates, hard tokens > 1)
        out = torch.zeros_like(flat_x)
        out.index_add_(0, indices.reshape(-1), y.reshape(-1, d))
        return out.reshape(orig_shape)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **CRITICAL: Causal future-token leakage in decoder-only LLMs.** Selecting `top-C` across a sequence or batch means token `t`'s eligibility to enter expert `e` depends on the scores of *future* tokens `t' > t`. During training, causal models can exploit this side-channel to sneak future sequence statistics into routing decisions—producing artificially great validation loss that **breaks completely** during single-token autoregressive decoding!
- **Per-token compute drops to zero for unchosen tokens:** Some tokens receive `0` experts (pure residual skip). That is beneficial for filler tokens in encoders, but verify at inference/eval that crucial rare tokens aren't inadvertently bypassed across consecutive layers.
- **Keep `gating` softmax over the `E` axis (not `T` axis):** Taking `softmax(..., dim=-1)` over experts before transposing keeps weights bounded and prevents a single batch outlier token from blowing up all experts' normalization constants.
- **Inference requires cross-batch buffering or causal relaxation:** True single-token generation cannot run `topk` across `T` tokens; causal deployments either restrict EC to encoder towers / vision backbones, or use learned threshold/sink proxies (which risk train-inference shift).

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `capacity_factor` | `2.0` | `1.0 – 2.0` | Average experts invoked per token (`C = cf * T / E`) |
| `router_dtype` | `fp32` | Recommended | Prevents BF16 `topk` tie jitter and softmax overflow |
| `n_experts` | `16 – 64` | Static batch balance works across `E` | Total expert pool size |
| `aux_loss` | `0.0` (none) | Omit load-balancing loss | Exact balance is structural |

## 100-Step Smoke Test

1. Assert `expert_counts == cap` identically for every single expert on every step (exact 1.00 max/mean load ratio).
2. Log histogram of "experts chosen per token": confirm healthy spread around `capacity_factor` (not degenerate where 10% of tokens take all slots).
3. **Causal sanity test (mandatory for decoders):** Perturb the last token `x[:, -1]` in a sequence and assert logits for positions `0 .. T-2` change by `0.0` — standard batch-level EC will **fail** this test immediately!

## When NOT to Use

- **Causal autoregressive LLM pre-training:** Standard Expert Choice leaks future-token information across the sequence/batch, causing silent train/eval/decode mismatch. Use `aux-loss-free-moe-balancing`, `global-batch-moe-load-balancing`, or `dropless-moe-megablocks` instead.
- **Latency-sensitive batch-size-1 decoding:** You cannot form meaningful cross-token `top-C` pools at decode time with a single query token per step.
