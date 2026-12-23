---
id: muon-rms-matching-and-split-qkv
name: "Muon Shape-Aware RMS Matching (`0.2 * sqrt(max(A,B))`) & Split/Paired-Head QKV Orthogonalization"
category: optimizers
modalities:
  - modality-agnostic
era: 2025
summary: "Scales each Muon direction by the dimensions of its logical matrix. Packed attention projections can keep a fused forward pass while using separate Q, K and V or paired KV head updates."
optimizes:
  - stability
  - sample-efficiency
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - Muon RMS Matching
  - Moonlight Muon Scaling
  - Split QKV Newton-Schulz
  - Paired-Head KV Orthogonalization
secondary_categories:
  - training-stability
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: [systems-throughput]
step_overhead: high-unless-fused
blast_radius: optimizer-loop
symptoms_addressed:
  - hp-transfer-failure
  - loss-spike
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - dion-and-dion2-distributed-orthonormalized
    - polar-express-and-normuon
    - adamw-decoupled
  conflicts_with: []
  evolved_from:
    - muon-optimizer
observations:
  - source_label: "Muon is Scalable for LLM Training (Moonshot AI / Moonlight, 2025)"
    date: "2025-02"
    scale:
      params_total: "800M dense"
      tokens: "4B of a 20B-token schedule"
    outcome: positive
    metric: "validation_loss"
    delta: "Shape-adjusted LR and explicit update normalization each reached 2.789 validation loss versus 2.812 for the common-scale baseline."
    notes: "Early comparison with a rectangular two-layer MLP. The separate dense scaling-law fit compares a full Muon recipe to AdamW."
    source_url: "https://arxiv.org/abs/2502.16982"
    locator: "Section 3.1, Table 1 and Equation 7"
  - source_label: "modded-nanogpt PR #253 (Split / Paired-Head QKV Orthogonalization)"
    date: "2026-04"
    scale:
      params_total: "124M GPT-2 speedrun scale"
      precision: "bf16"
    outcome: positive
    metric: "steps_and_time_to_3.28_val_loss"
    delta: "-10 steps, -0.4s wall-clock (val loss 3.2788 vs 3.2800 at 1480 steps)"
    notes: "Baseline already separated Q, K and V. Pairing heads within K and V slightly increased time per step. Time savings compare against 1490 steps, while losses compare at 1480 steps."
    source_url: "https://github.com/KellerJordan/modded-nanogpt/pull/253"
    locator: "PR #253 description & benchmark logs"
assumptions:
  relies_on:
    - "Hidden 2D weights receive Muon orthogonalized updates while embeddings, LM head, and 1D params remain on AdamW."
    - "Transformer weights stored in fused QKV buffers (`[3d, d]` or `[d_q + 2*d_kv, d]`) are sliced back into separate Q/K/V (or head-group) views before calling Newton-Schulz."
sources:
  - title: "Muon is Scalable for LLM Training (Moonshot AI)"
    url: "https://arxiv.org/abs/2502.16982"
    kind: paper
  - title: "modded-nanogpt PR #253 — Split / Paired-Head QKV Orthogonalization"
    url: "https://github.com/KellerJordan/modded-nanogpt/pull/253"
    kind: pull_request
---

## Mechanism

For a full-rank rectangular polar factor with shape `[A, B]`, the squared Frobenius norm is `min(A, B)`. Dividing by `A * B` and taking the square root gives element RMS `1 / sqrt(max(A, B))`. Moonlight multiplies by `0.2 * sqrt(max(A, B))` before applying the LR. Finite iterations and rank deficiency change the realized RMS. AdamW's own RMS varies with gradient history.

A single polar factor couples all rows through matrix products. Splitting a packed attention projection keeps the forward GEMM intact while giving Q, K and V independent updates. The paired-head experiment went one step further by subdividing K and V only.

## Minimal Clean-Room Pseudocode

Use this layout helper with the complete optimizer in [Muon](muon-optimizer.md). It assumes contiguous Q, then K, then V output rows, with the same head dimension. For grouped-query attention pass the actual KV head count.

```python
from torch import nn

def qkv_rows(projection: nn.Linear, q_heads: int, kv_heads: int,
             head_dim: int, pair_kv=False):
    if min(q_heads, kv_heads, head_dim) <= 0 or q_heads % kv_heads:
        raise ValueError("Invalid attention head counts")
    if pair_kv and kv_heads % 2:
        raise ValueError("Paired KV updates require an even KV head count")
    kv = (2 * head_dim,) * (kv_heads // 2) if pair_kv else (kv_heads * head_dim,)
    rows = (q_heads * head_dim,) + kv + kv
    if projection.weight.size(0) != sum(rows):
        raise ValueError("Packed projection size disagrees with head layout")
    return rows

def attention_partitions(projections, q_heads, kv_heads, head_dim, pair_kv=False):
    return {p.weight: qkv_rows(p, q_heads, kv_heads, head_dim, pair_kv)
            for p in projections}
```

Pass the returned mapping as `partitions=...` to `split_optimizers`, including the packed linears in its hidden allowlist. The optimizer splits momentum and weight views along axis zero, scales each block by its own shape and decays the whole weight once. The same mapping accepts `(d_ff, d_ff)` for a contiguous gate/up projection.

## Practitioner Gotchas

- Check the pack order against the forward reshape. Interleaved heads and transposed weights need a different partition even when dimensions match. Never assume equal thirds for GQA.
- **Wall-clock / tiny-tensor warning.** For runs below 50M parameters or with tight deadlines, use a 15–45% throughput loss versus fused AdamW as a sensitivity test for unbatched eager NS. Actual cost depends on shape and backend. Profile 4 vs 5 NS iterations and batch equal-size blocks independently. Blind `@torch.compile` on varying `qkv`, `proj`, `mlp_up` and `mlp_down` shapes can spend the budget compiling specializations.

## Knobs & Hyperparameters

Start with `target_rms=0.2` and tuned AdamW LR and decay as trial values. Applying both aspect-ratio scaling and RMS matching double-scales the update. Compare unsplit, Q/K/V and paired-KV partitions at fixed token and wall-clock budgets.

## 100-Step Smoke Test

For a synthetic `[16, 8]` weight with four query heads, two KV heads and head dimension two, expect `(8, 4, 4)`. Compare one packed update to independent projections with identical initial states and gradients. Perturbing only Q must leave K and V updates unchanged. Monitor finite per-block RMS and weight norms without requiring exact RMS equality.

## When NOT to Use

Skip finer splits when local shards cut across head boundaries or small products cost more than the saved iterations. Preserve partition metadata when resuming a checkpoint.
