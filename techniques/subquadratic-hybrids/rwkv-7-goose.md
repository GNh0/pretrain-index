---
id: rwkv-7-goose
name: "RWKV-7 \"Goose\" (Generalized Delta Rule RNN)"
hardware_backends: [cuda-ampere-ada]
category: subquadratic-hybrids
modalities:
  - text
  - audio
  - modality-agnostic
era: 2025
summary: "Advances the pure-RNN RWKV lineage with a generalized delta rule combining vector-valued decay gates, dynamic in-context learning rates, and decoupled erase/write vectors—provably recognizing all regular languages (breaking the TC^0 barrier of Transformers) with strict O(1) decode memory and time per token."
optimizes:
  - systems-throughput
  - downstream-inference
  - sample-efficiency
evidence_tier: T2_single_ablation
aliases:
  - RWKV-7
  - Goose
  - WKV-7
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: untested-at-scale
trades_off:
  - downstream-inference
blast_radius: distributed-kernel
symptoms_addressed:
  - oom-activation-memory
  - long-context-degradation
edges:
  requires: []
  synergizes_with:
    - hybrid-ssm-transformer-interleaving
  conflicts_with: []
  evolved_from:
    - gated-deltanet-linear-attention
    - gated-linear-attention-gla
observations:
  - source_label: "RWKV-7 'Goose' with Expressive Dynamic State Evolution (Peng et al., 2025)"
    date: "2025-03"
    scale:
      params_total: "0.1B-2.9B (trained up to 3.1T multilingual tokens)"
      tokens: "Up to 3.1T"
      precision: "bf16"
    outcome: positive
    metric: "multilingual_lm_and_state_tracking"
    delta: "Set new pure-RNN multilingual language modeling performance at matched scales and proved theoretical ability to recognize all regular languages (surpassing TC^0 Transformer/SSM expressivity limits) with constant O(1) inference memory per token"
    notes: "Uses a generalized delta rule with separate vector-valued decay w_t, removal key a_t, in-context learning rate, and value replacement vector; requires custom CUDA/Triton WKV-7 kernels for fast training."
    source_url: "https://arxiv.org/abs/2503.14456"
    locator: "Section 2-4, Theorem 1, Table 1-4"
  - source_label: "RWKV/RWKV-LM Official Repository"
    date: "2025-03"
    outcome: positive
    metric: "open_code_and_kernels"
    delta: "Provides reference WKV-7 CUDA kernels, training loops, and pretrained Goose checkpoints"
    source_url: "https://github.com/RWKV/RWKV-LM"
    locator: "RWKV-v7 implementation"
assumptions:
  relies_on:
    - "Custom CUDA/Triton WKV-7 kernel for chunked parallel training (pure PyTorch sequential loop is orders of magnitude too slow)"
    - "Careful low-rank LoRA-style parameterization of dynamic decay w_t, in-context learning rate a_t, and value-residual mixing"
  why_it_stalled: "Although extraordinarily efficient for edge/CPU/infinite-stream deployment, pure RNNs still slightly trail pure/hybrid softmax Transformers on extreme verbatim multi-needle copying (e.g., needle-in-1M-haystack exact lookup) without adding at least sparse softmax attention layers."
sources:
  - title: "RWKV-7 \"Goose\" with Expressive Dynamic State Evolution"
    url: "https://arxiv.org/abs/2503.14456"
    kind: paper
  - title: "RWKV-LM GitHub Repository"
    url: "https://github.com/RWKV/RWKV-LM"
    kind: repository
---

## Problem & Motivation

Standard Transformers—and diagonal SSMs like Mamba-1/2—cannot execute arbitrary finite-state-machine transitions (`NC^1`-complete state tracking) in constant depth because their transition matrices commute or stay restricted to `TC^0`. Meanwhile, standard DeltaNet ties the *erasure key* and *write key* to the same vector `k_t`, limiting expressive state updates.

**RWKV-7 "Goose"** decouples **channel-wise decay**, **removal direction**, and **replacement key** inside a pure `O(1)`-state RNN, giving each token its own dynamic low-rank matrix transition operator that can solve all regular languages (breaking `TC^0`) while maintaining zero KV-cache growth at any context length.

## Mechanism & Clean-Room Architecture

For each head with matrix state `S_t in R^{D x D}` (using column vectors `k_hat_t, k_tilde_t, v_t in R^D`, **channel-wise** vector decay `w_t in (0, 1)^D`, **removal key** normalized vector `k_hat_t` scaled by in-context learning rate `a_t in (0, 1)^D`, write key `k_tilde_t`, and value `v_t`):

`S_t = S_{t-1} (Diag(w_t) - k_hat_t (a_t * k_hat_t)^T) + v_t k_tilde_t^T`

Look closely at the **state transition matrix** `G_t = Diag(w_t) - k_hat_t (a_t * k_hat_t)^T` (where `*` denotes elementwise product):
- Because `a_t` is **vector-valued** (rather than a single scalar `beta_t`), the removal rank-1 term interacts asymmetrically with the diagonal decay `Diag(w_t)`.
- RWKV-7 also introduces **value residual mixing** across layers (`v_t` lerped dynamically with layer 0's `v_0`, closely related to `value-residual-learning`), **token-shift** (lerp between `x_t` and `x_{t-1}`), and **dynamic key-removal scaling** via compact low-rank MLPs (`LoRA`-style bottlenecks).
- Crucially, the update does **not** require `a_t` and `w_t` to share the same vector, allowing the state to selectively forget, retain, or flip signs across subspaces (`-1` eigenvalues allow parity and non-commutative group tracking!).

```python
import torch
import torch.nn.functional as F

def rwkv7_wkv_step_ref(
    S: torch.Tensor,        # [B, H, D, D] (FP32 state)
    r: torch.Tensor,        # [B, H, D] receptance (query)
    w: torch.Tensor,        # [B, H, D] channel-wise decay in (0, 1)
    k: torch.Tensor,        # [B, H, D] write key (k_tilde)
    v: torch.Tensor,        # [B, H, D] value
    kk: torch.Tensor,       # [B, H, D] normalized removal key (k_hat)
    a: torch.Tensor,        # [B, H, D] in-context learning rate in (0, 1)
):
    """Exact single-step RWKV-7 (Goose) generalized delta rule recurrence."""
    kk_n = F.normalize(kk.float(), p=2, dim=-1)
    sa = torch.einsum("bhvd,bhd->bhv", S, -kk_n)                # Read along -k_hat
    b = a.float() * kk_n                                        # Scaled removal vector
    # State evolution: diagonal decay + rank-1 generalized delta removal + outer write
    S_new = (
        S * w.float().unsqueeze(-2)                             # Diag(w_t) scaling
        + torch.einsum("bhv,bhd->bhvd", sa, b)                  # - (S k_hat) (a * k_hat)^T
        + torch.einsum("bhv,bhd->bhvd", v.float(), k.float())   # + v k_tilde^T
    )
    y = torch.einsum("bhvd,bhd->bhv", S_new, r.float())
    return y.to(v.dtype), S_new
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Mandatory custom WKV-7 kernel:** Unlike RetNet/Lightning, the generalized delta rule with asymmetric `a_t * k_hat_t` requires the custom chunked CUDA/Triton WKV-7 kernel from `RWKV-LM` (`fla` also hosts community Triton ports). Running the PyTorch loop above is strictly for unit testing.
- **FP32 state and strict `w_t` parameterization:** RWKV-7 parameterizes decay via `w_t = exp(-exp(-0.5) * sigmoid(z_t))` (keeping `w_t` smoothly inside `(0.54, 1.0)` rather than collapsing to `0`!). Naive `sigmoid` lets gradients vanish rapidly or saturate decay at early steps.
- **Low-rank adaptation bottleneck LR/WD sensitivity:** The small LoRA-style MLPs projecting `x_t` into `w_t`, `a_t`, `g_t` (output gate), and `v_first` mix coefficients are far more sensitive to weight decay and learning-rate scaling than dense FFN matrices; follow RWKV-LM's per-parameter optimizer grouping (`no_wd` on 1D/time-mix vectors and careful init on `a`/`w` biases).
- **Exact copy/verbatim retrieval ceiling:** Even with generalized delta transitions, a fixed `H * D * D` matrix state has bounded information capacity (Shannon limit). For exact verbatim lookup across 100K+ arbitrary tokens (UUIDs, code snippets), hybridize with sparse/full attention layers rather than expecting a pure RNN to match a 1M KV cache.
- **Do NOT drop `v_first` (value residual) or GroupNorm:** Per-head GroupNorm plus the `r * k * r_k` direct-bonus term stabilizes step-0 signal flow dramatically.

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| Head dim `D` | `64` | `64` | Sets fixed state size `H * D * D` per layer (small & SRAM-friendly!) |
| Decay `w_t` map | `exp(-exp(-0.5) * sigmoid(z))` | Smooth `(0.54, 1)` | Prevents premature zero-decay collapse |
| State precision | `fp32` | `fp32` | Essential for long-stream numerical stability |
| LoRA bottleneck | `~32-128` | Scales with `d_model` | Drives dynamic `w_t, a_t, g_t, v_first` |
| GroupNorm `eps` | `64e-5` (`1e-5 * 64`) | Scale-matched | Matches RWKV reference scaling |

## 100-Step Smoke Test

1. **Kernel-vs-reference parity:** Verify your WKV-7 CUDA/Triton kernel matches `rwkv7_wkv_step_ref` forward outputs and gradients (`dr, dw, dk, dv, da, dkk`) on `T = 256` within `< 1e-3`.
2. **State norm bound:** Run a random `T = 4096` sequence and confirm `||S_t||_F` remains stable (no exponential growth when `a_t` hits `1.0`).
3. **Regular-language probe (parity / modular sum):** Confirm gradient flow reaches `a_t` and `kk_t` cleanly (non-zero grads!).

## When NOT to Use

- Long-context exact-verbatim retrieval tasks (e.g., 1M-token code search, needle-in-a-haystack benchmarks) where a full/MLA/sparse KV cache or `kimi-delta-attention-kda` hybrid dominates.
- Teams wanting zero custom CUDA/Triton compilation dependencies (pure standard PyTorch SDPA is far simpler).
