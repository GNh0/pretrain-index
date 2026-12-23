---
id: exclusive-self-attention-xsa
name: "Learnable Gated Exclusive Self-Attention (XSA)"
hardware_backends: [hardware-agnostic, cuda-hopper-blackwell]
category: attention-mechanisms
modalities:
  - text
  - modality-agnostic
era: 2026
summary: "Adds a zero-initialized learnable per-(layer, head) gate that subtracts the self-value (v_i) aligned projection from each attention head's output, preventing heads from wasting capacity re-injecting information already carried in the residual stream x_i while preserving step-0 baseline equivalence."
optimizes:
  - sample-efficiency
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - XSA
  - Exclusive Self-Attention
  - Gated XSA
scale_regimes:
  - tiny-speedrun
  - small-mid
scaling_verdict: untested-at-scale
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
  - late-stage-plateau
edges:
  requires:
    - residual-skip-connections-and-unet-skips
  synergizes_with:
    - gated-attention
    - value-residual-learning
    - partial-key-offset-1layer-induction
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "modded-nanogpt PR #264 (Record #82, 2026)"
    date: "2026"
    scale:
      params_total: "124M (GPT-2 speedrun)"
      tokens: "FineWeb (val_loss <= 3.28)"
      hardware: "8xH100 / 8xH200"
    outcome: positive
    metric: "steps_and_wall_clock_to_target_loss"
    delta: "-30 training steps (-0.55s on 8xH200 / -0.7s on 8xH100) to reach FineWeb 3.28 val_loss target (Record #82)"
    notes: "Uses a zero-initialized learnable per-(layer, head) scalar gate controlling subtraction of the v_i-aligned component of the head's attention output on non-paired attention layers."
    source_url: "https://github.com/KellerJordan/modded-nanogpt/pull/264"
    locator: "PR #264 description and diff"
  - source_label: "modded-nanogpt PR #317 (Record #86, Remove Sparse Attention Gates & Improve XSA Lowering, 2026)"
    date: "2026-05"
    scale:
      params_total: "124M (GPT-2 speedrun)"
      tokens: "FineWeb (val_loss <= 3.28)"
      hardware: "8xH100 / 1xH100"
    outcome: positive
    metric: "wall_clock_and_xsa_overhead_reduction"
    delta: "-2.17s WR (-17.33s on 1xH100) by removing sparse attention gates and improving XSA lowering (Record #86)"
    notes: "Confounded change: PR #317 bundled removing sparse attention gates together with the improved algebraic XSA lowering."
    source_url: "https://github.com/KellerJordan/modded-nanogpt/pull/317"
    locator: "PR #317 description and diff"
assumptions:
  relies_on:
    - "Standard residual stream x + Attn(x) so token i's own features remain available without self-attention copying"
    - "Zero initialization of the per-head gate so optimization starts identically to standard attention"
  why_it_stalled: "Discovered and validated in 2026 speedrun Transformers (<500M); frontier-scale (10B-100B+) controlled ablations and compatibility with MLA/GQA serving pipelines are not yet published."
sources:
  - title: "modded-nanogpt PR #264: Learnable gated Exclusive Self-Attention (XSA)"
    url: "https://github.com/KellerJordan/modded-nanogpt/pull/264"
    kind: pull_request
  - title: "modded-nanogpt PR #317: Remove Sparse Attention Gates, Improve XSA Lowering"
    url: "https://github.com/KellerJordan/modded-nanogpt/pull/317"
    kind: pull_request
---

## Problem & Motivation

In a residual Transformer (`x_{l+1} = x_l + W_O Attn(x_l)`), token `i`'s current representation `x_i` is already present in the residual stream. Yet standard causal self-attention includes `j = i` in the softmax, so heads frequently route probability mass onto their own value vector `v_i`—acting as an expensive redundant skip connection (or an implicit sink) and compressing the subspace available for *cross-token* information mixing.

Hard-masking the diagonal `j = i` breaks early tokens (position `0` has no other keys!) and can hurt heads that genuinely benefit from self-routing. **Learnable Gated Exclusive Self-Attention (XSA)** takes a cleaner geometric approach: subtract a **gated projection** of the attention head output onto the unit direction of `v_i`.

## Mechanism & Clean-Room Architecture

After computing the standard FlashAttention output `y_i` for head `h` at token `i` (where `v_i` is that same head's value vector at token `i`), compute the component of `y_i` aligned with `v_i`:

`v_hat_i = v_i / (||v_i||_2 + eps)`
`y_i' = y_i - g_{l,h} * (y_i . v_hat_i) * v_hat_i`

where `g_{l,h}` is a learnable scalar per `(layer, head)` **initialized to `0.0`** (or bounded via sigmoid/tanh depending on variant; zero-init linear gate `g = 0` matches step-0 baseline exactly and lets the optimizer push `g -> 1` on heads that should become purely exclusive, or leave `g ~ 0` on heads that want self-information).

Notice this requires **zero modification to FlashAttention**! The diagonal `j = i` stays in FlashAttention's causal kernel, and XSA runs as a tiny fused epilogue over `[B, T, H, D]` right before `W_O`.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class GatedXSA(nn.Module):
    """Learnable per-head Exclusive Self-Attention epilogue (zero-init for step-0 parity)."""
    def __init__(self, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        # Zero-init guarantees exact equivalence to standard attention at step 0
        self.gate = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))

    def forward(self, attn_out: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # attn_out, v: [B, T, H, D] (for GQA, expand/broadcast v to match query heads H)
        y = attn_out.float()
        v_f = v.float()
        # Unit-normalize v_i along head dim; guard near-zero vectors with eps
        v_norm_sq = (v_f * v_f).sum(dim=-1, keepdim=True).clamp_min(self.eps)
        # Algebraic projection avoids an explicit sqrt/normalize tensor pass (PR #317 style)
        proj_coeff = (y * v_f).sum(dim=-1, keepdim=True) / v_norm_sq
        g = self.gate.view(1, 1, -1, 1)
        return (y - g * proj_coeff * v_f).to(attn_out.dtype)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Zero-vector division trap:** Always clamp `v_norm_sq >= eps` (in FP32!). During aggressive low-precision training or with zero-initialized value projections, `||v_i||^2 = 0` instantly generates `NaN` in backward pass.
- **Avoid materializing `v_hat` separately:** Using `(y . v) / (v . v + eps) * v` instead of `v_hat = normalize(v)` followed by `(y . v_hat) * v_hat` saves a square root and extra intermediate tensor read/write (matching the spirit of PR #317's faster algebraic rewrite).
- **Do NOT apply on pure first-token-only value heads or degenerate GQA:** With GQA, expand/broadcast `v` using `kv_head_idx` to match each query head `h` (do NOT overwrite `v` in place before other query heads in the group read it).
- **Weight decay exemption:** Keep `self.gate` exempt from weight decay so the optimizer can freely hold `g_{l,h} = 1.0` for exclusive heads.
- **Interaction with `value-residual-learning`:** When `v` is mixed with `v_0` (first layer's value), make sure XSA projects against the *actual* `v_i` tensor fed into attention—not the pre-residual raw projection.
- **Position-0 behavior:** Unlike hard masking `j < i`, subtracting `proj(y_0, v_0)` at position `0` sets `y_0' = 0` cleanly when `g = 1` without creating `softmax(-inf) = NaN`!

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| `gate` init | `0.0` | `0.0` | Guarantees exact baseline equivalence at step 0 |
| `gate` granularity | Per `(layer, head)` | Scalar per head | Very few parameters (`L * H` total) |
| Weight decay on `gate` | `0.0` | Always `0.0` | Exempt alongside RMSNorm gains |
| `eps` on `v_norm_sq` | `1e-6` | `1e-6` to `1e-5` | FP32 division guard |
| Target layers | Non-paired attn layers | All or subset | As validated in `modded-nanogpt` PR #264 |

## 100-Step Smoke Test

1. **Step-0 identity test:** Assert output matches vanilla attention bitwise (or `< 1e-6`) with `gate = 0.0`.
2. **Orthogonality test at `gate = 1.0`:** Manually set `gate = 1.0` and verify `(y_out * v).sum(dim=-1).abs().max() < 1e-4`.
3. **Gate trajectory:** Monitor `gate` per head over steps 1–100; confirm non-zero gradient flow and specialization (some heads climbing cleanly toward `0.3–1.0`, others staying near `0.0`).

## When NOT to Use

- Tiny models without residual connections (XSA relies on `x_i` still existing in the residual stream).
- Pipelines where adding an extra FP32 reduction epilogue per attention layer is not fused in `torch.compile`/Triton and introduces memory-bandwidth overhead larger than the sample-efficiency gain.
