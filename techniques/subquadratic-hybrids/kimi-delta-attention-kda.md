---
id: kimi-delta-attention-kda
name: "Kimi Linear & Kimi Delta Attention (KDA)"
hardware_backends: [cuda-ampere-ada]
category: subquadratic-hybrids
modalities:
  - text
  - multimodal
era: 2025
summary: "Refines Gated DeltaNet with fine-grained channel-wise (diagonal matrix) decay gates Diag(alpha_t) and a specialized Diagonal-Plus-Low-Rank (DPLR) chunkwise parallel algorithm. Interleaved 3:1 with full MLA layers, Kimi Linear cuts KV cache up to 75% and reaches up to 6x decode throughput at 1M context while beating full attention."
optimizes:
  - sample-efficiency
  - systems-throughput
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - KDA
  - Kimi Linear
  - Kimi Delta Attention
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: distributed-kernel
symptoms_addressed:
  - oom-activation-memory
  - long-context-degradation
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - multi-head-latent-attention
    - hybrid-ssm-transformer-interleaving
    - qk-norm
    - fine-grained-and-shared-experts-moe
  conflicts_with: []
  evolved_from:
    - gated-deltanet-linear-attention
    - gated-linear-attention-gla
observations:
  - source_label: "Kimi Linear: An Expressive, Efficient Attention Architecture (Moonshot AI, 2025)"
    date: "2025-10"
    scale:
      params_total: "48B MoE (3B active)"
      tokens: "1.4T+ (plus 1M context evaluation)"
      seq_len: "Up to 1M"
      precision: "bf16"
    outcome: positive
    metric: "quality_kv_cache_and_decode_throughput"
    delta: "Outperformed full attention (MLA) and Gated DeltaNet hybrids across matched training, long-context, and RL benchmarks while cutting KV cache usage up to 75% and delivering up to 6x faster decode throughput at 1M context"
    notes: "Interleaves 3 KDA layers per 1 full NoPE MLA layer; uses a tailored DPLR chunkwise parallel kernel extending flash-linear-attention."
    source_url: "https://arxiv.org/abs/2510.26692"
    locator: "Section 2-4, Figure 1-5, Table 1-4"
  - source_label: "MoonshotAI/Kimi-Linear Official Repository"
    date: "2025-10"
    outcome: positive
    metric: "open_weights_and_kernels"
    delta: "Releases open 48B-A3B Kimi Linear checkpoints and kernel integrations"
    source_url: "https://github.com/MoonshotAI/Kimi-Linear"
    locator: "README and model implementation"
assumptions:
  relies_on:
    - "Custom DPLR chunkwise parallel Triton/CUDA kernel for per-channel decay prefix sums and WY triangular inversion"
    - "FP32 recurrent state and log-decay prefix sums across chunk boundaries"
    - "Periodic full MLA layers (3:1 KDA:MLA) for exact multi-needle long-range recall"
  why_it_stalled: "Active 2025-2026 frontier candidate; main adoption barrier is kernel engineering complexity (DPLR chunkwise backward pass + serving-engine support for hybrid MLA + KDA states)."
sources:
  - title: "Kimi Linear: An Expressive, Efficient Attention Architecture"
    url: "https://arxiv.org/abs/2510.26692"
    kind: paper
  - title: "MoonshotAI/Kimi-Linear GitHub Repository"
    url: "https://github.com/MoonshotAI/Kimi-Linear"
    kind: repository
---

## Problem & Motivation

`gated-deltanet-linear-attention` multiplies the entire recurrent memory matrix `S_{t-1}` by a single **scalar** forget gate `alpha_t` per head—meaning all feature channels in a head must forget at the exact same rate! In contrast, `gated-linear-attention-gla` offers fine-grained **channel-wise** decay gates `alpha_t in (0, 1)^{d_k}`, letting some memory slots hold persistent document identity while others decay within a few tokens—but lacks DeltaNet's error-correcting key-value overwrite.

**Kimi Delta Attention (KDA)** unifies both: it puts a **diagonal matrix gate** `Diag(alpha_t)` directly inside the gated delta rule, unlocking precise per-channel forgetting *and* targeted associative overwrite inside a 3:1 hybrid with full MLA attention.

## Mechanism & Clean-Room Architecture

For head state `S_t in R^{d_k x d_v}`, L2-normalized query/key `q_t, k_t in R^{d_k}`, value `v_t in R^{d_v}`, per-channel decay vector `alpha_t in (0, 1)^{d_k}`, and scalar write rate `beta_t in (0, 1)`:

`S_t = (I - beta_t k_t k_t^T) * Diag(alpha_t) * S_{t-1} + beta_t k_t v_t^T`

Notice the state transition matrix `(I - beta_t k_t k_t^T) Diag(alpha_t)` has **Diagonal-Plus-Low-Rank (DPLR)** structure! Unlike full general matrices (which are expensive to invert in parallel), a specialized DPLR chunkwise parallel formulation computes intra-chunk interactions and cumulative log-decay `g_t = sum_{i<=t} log(alpha_i)` in parallel on Tensor Cores using a refined WY representation.

Kimi Linear pairs:
- **3 KDA layers** (with short causal `conv1d` on `Q, K, V`, L2-normalized `Q, K`, low-rank parameterized channel-wise decay gate `alpha_t`, and per-head RMSNorm + output sigmoid/SwiGLU gate)
- **1 full NoPE MLA layer** (notice: **NoPE** on the global MLA layer because KDA already provides rich implicit positional state!)

```python
import torch
import torch.nn.functional as F

def kda_step_ref(
    S: torch.Tensor,      # [B, H, D_k, D_v] (FP32 state)
    q: torch.Tensor,      # [B, H, D_k]
    k: torch.Tensor,      # [B, H, D_k]
    v: torch.Tensor,      # [B, H, D_v]
    alpha: torch.Tensor,  # [B, H, D_k] channel-wise decay in (0, 1)
    beta: torch.Tensor,   # [B, H] scalar delta write rate in (0, 1)
):
    """Single-step KDA recurrence reference (use DPLR chunkwise Triton kernel for training)."""
    q_n = F.normalize(q.float(), p=2, dim=-1)
    k_n = F.normalize(k.float(), p=2, dim=-1)
    # 1. Per-channel diagonal decay: scale each key-row of S by alpha_t
    S_dec = S * alpha.float().unsqueeze(-1)
    # 2. Delta-rule error-correcting overwrite along k_n
    old_v = torch.einsum("bhkv,bhk->bhv", S_dec, k_n)
    delta_v = (v.float() - old_v) * beta.float().unsqueeze(-1)
    S_new = S_dec + torch.einsum("bhk,bhv->bhkv", k_n, delta_v)
    y = torch.einsum("bhkv,bhk->bhv", S_new, q_n)
    return y.to(v.dtype), S_new
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Mandatory FP32 log-decay prefix sums (`cumsum(log(alpha))`):** Subtracting `g_i - g_j` inside chunks before `exp()` amplifies rounding errors wildly in BF16 and causes NaNs or silent memory drift on long sequences. Always store and accumulate `g` and `S` in FP32, and clamp `log(alpha)` away from `-inf` (`alpha >= 1e-4` or use `-softplus(...)` parameterization directly in log space!).
- **Mandatory L2 normalization of `k_t`:** Just like Gated DeltaNet, if `||k_t||_2 > 1` with `beta_t > 0`, the Householder factor `(I - beta_t k_t k_t^T)` becomes expansive and explodes `S_t`.
- **Order of `Diag(alpha)` vs Householder factor:** Applying decay *first* (`(I - beta k k^T) Diag(alpha) S`) keeps the exact key-value overwrite aligned with the decayed state; swapping them leaves old decayed projections slightly inconsistent with the DPLR WY kernel math.
- **NoPE on interleaved MLA layers:** Kimi Linear deliberately drops RoPE on its full MLA layers (`1` every `4` layers), simplifying long-context extrapolation to 1M tokens because KDA layers already track sequential position implicitly.
- **Low-rank decay projection for parameter efficiency:** Projecting full `d_model -> H * d_k` directly for `alpha_t` is bulky; using a compact bottleneck (`d_model -> r -> H * d_k`) cuts params/FLOPs cleanly.
- **Serving-engine hybrid cache:** Decode serving must manage both the fixed-size KDA recurrent matrix states (3/4 of layers) *and* paged MLA latent KV caches (1/4 of layers)—verify prefix-caching semantics if rolling out to production.

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| Hybrid ratio | `3 KDA : 1 NoPE MLA` | `3:1` | Cuts KV cache ~75% vs pure MLA |
| `alpha_t` granularity | Per-channel `[H, D_k]` | `[H, D_k]` | Key upgrade over Gated DeltaNet scalar `alpha` |
| `k_t`, `q_t` normalization | L2 norm (`‖k‖ = 1`) | Mandatory | Guarantees contractive Householder update |
| State & prefix-sum dtype | `fp32` | `fp32` | Prevents decay underflow and WY drift |
| Short causal `conv1d` | `kernel_size = 4` | `3` to `4` | Applied to `Q, K, V` before recurrence |

## 100-Step Smoke Test

1. **Chunkwise-vs-step parity:** Compare your DPLR chunkwise Triton kernel against `kda_step_ref` over `T = 512` random tokens (including aggressive small `alpha` values near `0.1`); max error must stay `< 1e-3`.
2. **State norm stability:** Assert `||S_t||_F` remains bounded and finite with zero `NaN`/`Inf` across random sequences up to `T = 8192`.
3. **Decay diversity audit:** Verify learned `alpha_t` channels spread across both fast-forgetting (`~0.5`) and slow-retaining (`~0.99+`) regimes rather than collapsing uniformly to `0` or `1`.

## When NOT to Use

- Stacks locked into pure FlashAttention-only inference frameworks that cannot maintain recurrent `[B, H, D_k, D_v]` state buffers alongside paged KV caches.
- Ultra-short sequence workloads (`T <= 2K`) where kernel launch overhead of DPLR chunkwise WY inversions exceeds quadratic attention cost.
- **Evidence caveat:** Current frontier validation (`scales-up`) comes from a single lab's 48B-A3B MoE model (1.4T tokens); independent dense and multi-lab frontier replications are still pending.
