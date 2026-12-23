---
id: partial-key-offset-1layer-induction
name: "Partial Key Offset on Stationary Head Dimensions (1-Layer Induction)"
hardware_backends: [hardware-agnostic, cuda-hopper-blackwell]
category: attention-mechanisms
modalities:
  - text
  - modality-agnostic
era: 2025
summary: "Shifts only the unrotated (stationary / non-RoPE) channels of the attention key tensor K forward by 1 token position on long-window layers, allowing a single attention head to match both the current token and its preceding token simultaneously and unlock 1-layer induction heads at near-zero FLOP cost."
optimizes:
  - compute-efficiency
  - sample-efficiency
evidence_tier: T2_single_ablation
aliases:
  - Partial Key Offset
  - 1-Layer Induction Key Shift
  - Stationary Key Shift
scale_regimes:
  - tiny-speedrun
  - small-mid
scaling_verdict: untested-at-scale
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
edges:
  requires:
    - partial-rope-fractional-rotation
  synergizes_with:
    - smear-gate-embedding-mixing
    - sliding-window-and-hybrid-local-global-attention
    - exclusive-self-attention-xsa
  conflicts_with: []
  evolved_from:
    - partial-rope-fractional-rotation
observations:
  - source_label: "modded-nanogpt PR #169 (Record #49, ClassicLarry, 2025)"
    date: "2025-12"
    scale:
      params_total: "124M (GPT-2 speedrun)"
      tokens: "FineWeb (val_loss <= 3.28)"
      hardware: "8xH100"
    outcome: positive
    metric: "steps_and_wall_clock_to_target_loss"
    delta: "-50 training steps and -2.4s wall-clock to reach FineWeb 3.28 val_loss target (Record #49)"
    notes: "Applied specifically to the non-RoPE stationary channels (d//4:d//2 and mirrored second half) of K on long-window attention layers, turning 2-layer induction into a 1-layer primitive."
    source_url: "https://github.com/KellerJordan/modded-nanogpt/pull/169"
    locator: "PR #169 description and diff"
assumptions:
  relies_on:
    - "Partial RoPE where a subset of key head dimensions carry unrotated content features"
    - "Strictly causal right-shift (moving key t-1 into slot t) with zero padding at slot 0 so no future token leaks backward"
  why_it_stalled: "Proven impressively in tiny speedrun Transformers (<500M) with Partial RoPE; remains untested publicly at 10B-100B+ frontier scale where multi-layer induction capacity is abundant and serving engines expect unshifted KV cache writes."
sources:
  - title: "modded-nanogpt PR #169: Partial key offset for 1-layer induction"
    url: "https://github.com/KellerJordan/modded-nanogpt/pull/169"
    kind: pull_request
---

## Problem & Motivation

In-context copying and pattern completion rely heavily on **induction heads** (`[A][B] ... [A] -> [B]`). Standard causal Transformers require **two sequential layers** to implement an induction head: a previous-token head in layer `l` copies features of `[A]` into position `[B]`, and an induction head in layer `l+1` matches query `[A]` against that shifted key at `[B]` to retrieve value `[B]`.

In shallow or compute-constrained networks, burning an entire layer's depth just to shift keys by 1 position wastes capacity. **Partial Key Offset** achieves the same 1-token lag *inside a single layer* by shifting only the stationary (non-RoPE) channels of `K` forward by 1 position before attention.

## Mechanism & Clean-Room Architecture

Given key tensor `k` of shape `[B, T, H, D]` using `partial-rope-fractional-rotation` (half-split `rotate_half` layout where `[0 : d_rot]` and `[D//2 : D//2 + d_rot]` are rotated, and the remaining stationary channels are unrotated):
- Keep the **RoPE-rotated** channels at position `t` untouched so exact token-position matching remains intact.
- **Right-shift** the stationary (non-RoPE) channels forward by 1 token along the sequence dimension: slot `t` receives `k[t-1]`, and slot `0` receives `0` (strictly causal!).

Now when query `q_t` attends to key slot `j`, half of its dot product matches *token `j`* (via RoPE channels) while the other half matches *token `j-1`* (via shifted stationary channels), retrieving `v_j` in **one layer**.

```python
import torch

def apply_partial_key_offset(k: torch.Tensor, rope_half_frac: float = 0.5) -> torch.Tensor:
    """Strictly causal 1-token forward shift on non-RoPE stationary channels of K.
    Assumes half-split rotate_half layout: k has shape [B, T, H, D].
    Matches modded-nanogpt PR #169 layout (e.g., d//4:d//2 and 3d//4:d when rotary_pct=0.5).
    """
    B, T, H, D = k.shape
    half = D // 2
    r = int(half * rope_half_frac)  # rotated dims in each half (e.g. D//4 when rope_half_frac=0.5)
    if r >= half:
        return k  # No stationary dims to shift

    k_out = k.clone()
    # Shift first stationary slice [r : half] forward by 1 token
    k_out[:, 1:, :, r:half] = k[:, :-1, :, r:half]
    k_out[:, 0, :, r:half] = 0
    # Shift mirrored second stationary slice [half + r : D] forward by 1 token
    k_out[:, 1:, :, half + r:D] = k[:, :-1, :, half + r:D]
    k_out[:, 0, :, half + r:D] = 0
    return k_out
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Layout mismatch silently ruins RoPE:** The slice indices `[d//4:d//2]` and `[3*d//4:d]` are specific to the **`rotate_half` split-half convention** with 50% RoPE! If your codebase uses *interleaved* `(even, odd)` RoPE pairs or contiguous `[0 : d_rot]` partial RoPE (like DeepSeek MLA's `qk_rope_head_dim`), shifting the wrong slice corrupts rotated positional phases and breaks convergence.
- **Document packing boundary leak:** When packing multiple documents into one contiguous sequence `T`, `k[:, 1:] = k[:, :-1]` leaks the **last token of document `m`** into the stationary key slice of **token 0 of document `m+1`**! Always zero out the shifted stationary slice at every document-start boundary (`bos_mask` / `cu_seqlens` starts).
- **Inference KV-cache coupling:** At decode step `t`, you must retain the previous token's unshifted stationary key slice (`prev_k_stat`) so you can write the shifted key into slot `t` of the KV cache.
- **Avoid full-channel shift:** Shifting *all* channels of `K` destroys direct token-to-token matching (e.g., copying `[A]` directly to `[A]`). Always leave the rotated (or a subset of) channels unshifted.
- **Window placement:** In `modded-nanogpt`, partial key offset is applied on long-window layers (not every layer indiscriminately); check whether shifting all layers vs alternating layers helps your architecture.

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| Shifted slice fraction | `50%` of `D` (stationary dims) | `25%` to `75%` | Coupled directly to `partial-rope-fractional-rotation` |
| Shift offset | `+1` token (causal right-shift) | `1` | Moves `k[t-1] -> k[t]`; slot 0 zeroed |
| Target layers | Long-window / global layers | Alternating or all | Matches PR #169 design |
| Packed-doc reset | Zero at doc starts | Required | Prevents cross-document key leakage |

## 100-Step Smoke Test

1. **Zero future leakage test:** Perturb token `t + 1` in the input sequence and verify `k_out[:, t]` is bit-identical across all channels.
2. **Boundary reset check:** On a packed two-document sequence, verify `k_out[:, doc2_start]` has exact zeros in the shifted stationary slices.
3. **Induction loss curve:** Verify early bigram/repetition validation loss (steps 50–100) drops faster than the unshifted Partial RoPE baseline on synthetic `[A B ... A] -> B` probes.

## When NOT to Use

- Full-RoPE (`rotary_pct = 1.0`) models with no stationary key channels unless you split out an unrotated slice first.
- Production serving pipelines that cannot easily store the 1-token `prev_k_stat` carry buffer or modify KV-cache write logic during prefill-to-decode handoff.
