---
id: per-head-muon-orthogonalization
name: Per-Head Muon Orthogonalization
category: optimizers
modalities:
  - modality-agnostic
era: 2026
summary: "Partitions attention projection momentum matrices along the head dimension and executes Newton-Schulz orthogonalization independently per head block rather than across the full coupled projection matrix, preventing dominant heads from distorting other heads' singular spectra."
optimizes:
  - stability
  - sample-efficiency
  - compute-efficiency
evidence_tier: T3_production_adopted
aliases:
  - Per-Head Muon
  - Block-Head Newton-Schulz
secondary_categories:
  - training-stability
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
step_overhead: high-unless-fused
blast_radius: optimizer-loop
symptoms_addressed:
  - logit-explosion
  - loss-spike
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - muon-rms-matching-and-split-qkv
    - qk-clip-muonclip
    - kimi-delta-attention-kda
    - multi-head-latent-attention
  conflicts_with: []
  evolved_from:
    - muon-rms-matching-and-split-qkv
    - muon-optimizer
observations:
  - source_label: "Kimi K3 (Moonshot AI)"
    date: "2026-07"
    scale:
      params_total: "2.8T"
      params_active: "104B"
      seq_len: 1048576
      precision: "bf16"
    outcome: positive
    metric: "attention_head_optimization_stability"
    delta: "Upgraded Muon from whole-matrix Q/K/V orthogonalization to per-head Newton-Schulz blocks on the 93-layer hybrid (69 KDA + 24 Gated MLA) Kimi K3 backbone"
    notes: "Follows Kimi K2's MuonClip and Moonlight's RMS matching; part of the Kimi K3 recipe reporting ~2.5x scaling efficiency vs Kimi K2."
    source_url: "https://arxiv.org/abs/2607.24653"
    locator: "Section 2.5 (Per-Head Muon)"
  - source_label: "Kimi K2 Technical Report (Predecessor Context)"
    date: "2025-07"
    scale:
      params_total: "1T"
      params_active: "32B"
      tokens: "15.5T"
      precision: "bf16"
    outcome: positive
    metric: "max_logit_stability"
    delta: "Zero loss spikes across 15.5T tokens using distributed Muon + per-head QK-Clip (tau=100), motivating finer per-head treatment in Muon updates"
    notes: "Kimi K2 applied per-head rescaling at the logit-clipping step; Kimi K3 pushes head decoupling directly into Newton-Schulz orthogonalization."
    source_url: "https://arxiv.org/abs/2507.20534"
    locator: "Section 2.2 / Optimizer"
assumptions:
  relies_on:
    - "Batched GEMM support for running Newton-Schulz across [H, d_head, d_model] tensors without serial Python loops."
    - "Per-head RMS rescaling matches the head block shape rather than the full concatenated matrix."
  why_it_stalled: "Whole-matrix orthogonalization couples all attention heads into a single SVD/polar factor, letting a few high-gradient induction/retrieval heads dominate normalization and suppress updates on quieter heads."
sources:
  - title: "Kimi K3: Open Frontier Intelligence"
    url: "https://arxiv.org/abs/2607.24653"
    kind: report
  - title: "MoonshotAI/Kimi-K3"
    url: "https://github.com/MoonshotAI/Kimi-K3"
    kind: repository
  - title: "Kimi K2: Open Agentic Intelligence"
    url: "https://arxiv.org/abs/2507.20534"
    kind: report
---

## Mechanism

Standard `muon-optimizer` runs Newton-Schulz polar decomposition on each 2D parameter matrix as a single monolithic block. Even after separating fused `Q`/`K`/`V` projections (`muon-rms-matching-and-split-qkv`), a single projection matrix like `W_q` (`[n_heads * d_head, d_model]`) still concatenates **dozens of functionally independent attention heads**.

In multi-head attention (and especially hybrid `KDA` + `MLA` backbones), individual heads develop vastly different gradient scales and roles (e.g., sharp positional/induction heads vs smooth semantic aggregators). Orthogonalizing `W_q` globally forces the polar factor to balance singular values *across* heads jointly—allowing a few noisy/spiky heads to skew the update step of unrelated heads.

**Per-Head Muon** reshapes each attention projection momentum matrix `M` into `[n_heads, d_head, d_in]` (or `[n_heads, d_out, d_head]` for `W_o` transposed) and executes **batched Newton-Schulz iterations independently on every head slice `M[h]`**, followed by shape-matched RMS scaling (`0.2 * sqrt(max(d_head, d_in))`). Each head therefore receives its own well-conditioned, approximately semi-orthogonal update step decoupled from peer heads' gradient norms.

## Minimal Clean-Room Pseudocode

```python
import math
import torch

def newton_schulz_batched(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    # G: [H, m, n] — batched polar factor approximation in BF16
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-2, -1)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.transpose(-2, -1)
    return X

@torch.no_grad()
def per_head_muon_step(
    W: torch.Tensor,        # [H * d_head, d_in] (head_dim_axis=0) or [d_out, H * d_head] (head_dim_axis=1 for W_o)
    M: torch.Tensor,        # momentum buffer, same shape as W
    n_heads: int,
    d_head: int,
    lr: float,
    wd: float = 0.1,
    target_rms: float = 0.2,
    steps: int = 5,
    head_dim_axis: int = 0,
):
    if head_dim_axis == 0:
        d_in = W.shape[1]
        M_heads = M.view(n_heads, d_head, d_in)
        O_heads = newton_schulz_batched(M_heads, steps=steps)
        # Scale using the PER-HEAD block shape (d_head, d_in), NOT (H * d_head, d_in)!
        scale = target_rms * math.sqrt(max(d_head, d_in))
        W_heads = W.view(n_heads, d_head, d_in)
        if wd != 0.0:
            W_heads.mul_(1.0 - lr * wd)
        W_heads.add_(O_heads.to(W.dtype), alpha=-lr * scale)
    elif head_dim_axis == 1:
        d_out = W.shape[0]
        M_heads = M.view(d_out, n_heads, d_head).transpose(0, 1)  # [H, d_out, d_head]
        O_heads = newton_schulz_batched(M_heads, steps=steps).transpose(0, 1).reshape_as(W)
        scale = target_rms * math.sqrt(max(d_out, d_head))
        if wd != 0.0:
            W.mul_(1.0 - lr * wd)
        W.add_(O_heads.to(W.dtype), alpha=-lr * scale)
    else:
        raise ValueError(f"head_dim_axis must be 0 or 1, got {head_dim_axis}")
```

## Hyperparameter Knobs & Safe Defaults

- **Block shape scaling:** Use `target_rms * sqrt(max(d_head, d_in))` (with `target_rms = 0.2` matching `Moonlight` RMS matching). **Never** mix in `sqrt(max(H * d_head, d_in))`, which inflates LR by `sqrt(H)` on tall `Q` projections.
- **Batched vs looped NS:** Always execute `newton_schulz_batched` on `[H, d_head, d_in]` with batched matmul (`bmm`/`@`) to keep GPU SM occupancy high; a Python loop over `64–128` heads causes severe kernel-launch overhead.
- **Which projections:** Apply to head-partitioned `Q`, `K`, `V`, output `O`, and linear-attention (`KDA`) per-head projections; keep embeddings, router, norms, and `lm_head` on AdamW.

## 100-Step Smoke Test

- Verify **every head `h`** achieves near-identical update RMS `≈ 0.20 ± 0.03` even when one synthetic head's momentum buffer is multiplied by `100x` (confirming cross-head isolation!).
- Confirm `per_head_muon_step` modifies `W` in-place without breaking contiguity or causing unnecessary memory copies.
- Measure optimizer step time vs full-matrix Muon; batched NS on `[H, d_head, d_in]` is actually *cheaper* in FLOPs when `d_head < d_in` because `A = X @ X^T` shrinks from `[H*d_head, H*d_head]` to `H` matrices of size `[d_head, d_head]`!

## Tradeoffs, Failure Modes & Scale Behavior

- **Compute bonus on wide `Q`:** Because `A = X X^T` is quadratic in the smaller dimension (`H` blocks of `d_head^2` instead of `(H * d_head)^2`), per-head NS cuts orthogonalization FLOPs dramatically on wide multi-head projections (`H = 64–128`).
- **Low-rank / tiny-head caution:** If `d_head` is very small (`<= 32`), batched matrices may become launch-bound or slightly noisier in polar convergence; consider grouping 2–4 heads into one block (`paired-head` style) if hardware utilization drops.
- **Still watch attention logit growth:** Per-head orthogonalization improves head conditioning, but pairing with `qk-clip-muonclip` or `qk-norm` remains advisable at trillion-token scale to guard against slow logit-norm creep.
