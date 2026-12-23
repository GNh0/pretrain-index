---
id: gated-linear-attention-gla
name: "Gated Linear Attention (GLA)"
hardware_backends: [cuda-ampere-ada]
category: subquadratic-hybrids
modalities:
  - text
  - audio
  - modality-agnostic
era: 2023
summary: "Upgrades un-gated linear attention with data-dependent, elementwise forget gates inside the 2D outer-product recurrent state update, paired with an IO-aware chunkwise parallel Triton algorithm (flash-linear-attention) that became the foundational kernel substrate for Gated DeltaNet, KDA, and modern linear hybrids."
optimizes:
  - systems-throughput
  - downstream-inference
  - sample-efficiency
evidence_tier: T2_single_ablation
aliases:
  - GLA
  - Gated Linear Attention
  - Flash Linear Attention
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - sample-efficiency
blast_radius: distributed-kernel
symptoms_addressed:
  - oom-activation-memory
  - low-mfu
  - long-context-degradation
edges:
  requires: []
  synergizes_with:
    - hybrid-ssm-transformer-interleaving
    - qk-norm
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Gated Linear Attention Transformers with Hardware-Efficient Training (Yang et al., ICML 2024)"
    date: "2023-12"
    scale:
      params_total: "340M-1.3B"
      tokens: "15B-100B"
      precision: "bf16"
    outcome: positive
    metric: "throughput_and_perplexity"
    delta: "Matched or outperformed Mamba and RetNet on language modeling and length extrapolation while achieving faster training throughput than FlashAttention-2 at long sequences via chunkwise IO-aware Triton kernels"
    notes: "Directly sparked the open-source fla-org/flash-linear-attention library used across Gated DeltaNet, KDA, GSA, and modern linear hybrids."
    source_url: "https://arxiv.org/abs/2312.06635"
    locator: "Section 3-5, Table 1-4"
  - source_label: "fla-org/flash-linear-attention Repository"
    date: "2024-01"
    outcome: positive
    metric: "ecosystem_kernel_substrate"
    delta: "Provides standard Triton chunkwise parallel kernels for GLA, DeltaNet, Gated DeltaNet, KDA, and Lightning Attention"
    source_url: "https://github.com/fla-org/flash-linear-attention"
    locator: "README and fla/ops/gla"
assumptions:
  relies_on:
    - "Chunkwise parallel Triton kernel (fla.ops.gla) computing intra-chunk quadratic matmuls and inter-chunk decaying states in SRAM"
    - "Strict FP32 cumulative log-decay sums and recurrent state accumulation to prevent underflow/NaN"
  why_it_stalled: "Additive outer-product writes without error-correcting overwrite saturate on dense associative recall and multi-needle tasks, motivating direct successors Gated DeltaNet and Kimi Delta Attention (KDA) that add delta-rule overwrite."
sources:
  - title: "Gated Linear Attention Transformers with Hardware-Efficient Training"
    url: "https://arxiv.org/abs/2312.06635"
    kind: paper
  - title: "flash-linear-attention (fla-org)"
    url: "https://github.com/fla-org/flash-linear-attention"
    kind: repository
---

## Problem & Motivation

Classical un-gated linear attention (`S_t = S_{t-1} + k_t v_t^T`) can never *forget* outdated context: as sequences stretch past a few thousand tokens, old irrelevant associations pile up forever inside the fixed `d_k × d_v` state, degrading recall sharply. Adding a static exponential decay (RetNet, `lightning-attention-linear`) helps globally, yet cannot react dynamically to semantic boundaries like topic shifts or `<EOS>` tokens.

**Gated Linear Attention (GLA)** introduces a **data-dependent, channel-wise forget gate** `alpha_t in (0, 1)^{d_k}` directly inside the outer-product recurrence—*and* pairs it with an **IO-aware chunkwise parallel Triton algorithm** that finally made gated linear RNNs faster than FlashAttention-2 on Tensor Cores.

## Mechanism & Clean-Room Architecture

For each head with matrix state `S_t in R^{d_k x d_v}`:

`S_t = Diag(alpha_t) * S_{t-1} + k_t v_t^T`
`o_t = q_t^T S_t`

In practice, `alpha_t` is parameterized via a **low-rank projection** into log space (avoiding huge `d_model -> H * d_k` matrices and ensuring stable decay):
`log_alpha_t = F.logsigmoid(W_g2(W_g1 x_t)) / tau` (where temperature `tau`, e.g. `16.0`, biases initial forgetting gently near `1.0`!).

During **chunkwise parallel training** (chunk size `C = 64`), compute cumulative log-decay `b_t = sum_{i=start}^{t} log_alpha_i` in FP32 inside each chunk:
- **Inter-chunk:** Pass `S` across chunks via `S_{c} = exp(b_{end}) * S_{c-1} + K_{scaled}^T V`.
- **Intra-chunk:** Evaluate `(Q_scaled K_scaled^T * M_causal) V` as a fast parallel Tensor Core matmul inside SRAM.

Output is normalized per head (`RMSNorm`) and multiplied by a SwiGLU-style output gate `silu(W_o_gate x_t)` before `W_O`.

```python
import torch
import torch.nn.functional as F

def gla_chunk_ref(
    q: torch.Tensor,          # [B, H, T, D_k]
    k: torch.Tensor,          # [B, H, T, D_k]
    v: torch.Tensor,          # [B, H, T, D_v]
    log_alpha: torch.Tensor,  # [B, H, T, D_k] strictly <= 0 (e.g. logsigmoid / tau)
    chunk_size: int = 64,
    scale: float | None = None,
) -> torch.Tensor:
    """Clean-room chunkwise GLA reference (FP32 state & log-decay accumulation).
    In production, call fla.ops.gla.chunk_gla for fast Triton Tensor Core execution.
    """
    B, H, T, Dk = q.shape
    Dv = v.shape[-1]
    scale = scale if scale is not None else (Dk ** -0.5)
    out = torch.empty((B, H, T, Dv), device=q.device, dtype=v.dtype)

    S = torch.zeros((B, H, Dk, Dv), device=q.device, dtype=torch.float32)
    for s in range(0, T, chunk_size):
        e = min(s + chunk_size, T)
        C = e - s
        qc = q[:, :, s:e, :].float() * scale
        kc = k[:, :, s:e, :].float()
        vc = v[:, :, s:e, :].float()
        gc = log_alpha[:, :, s:e, :].float().cumsum(dim=2)          # [B, H, C, D_k]

        # Inter-chunk output: Q * exp(g) @ S
        o_inter = torch.matmul(qc * torch.exp(gc), S)

        # Intra-chunk output via safe shifted log-decay differences (prevents exp overflow!)
        # Note: Triton kernel handles diagonal tile shifts stably in SRAM
        g_end = gc[:, :, -1:, :]                                    # [B, H, 1, D_k]
        o_intra = torch.zeros((B, H, C, Dv), device=q.device, dtype=torch.float32)
        for i in range(C):
            # Decay factor for key j <= i: exp(g[i] - g[j]) <= 1.0 (safe!)
            d_ij = torch.exp((gc[:, :, i:i+1, :] - gc[:, :, :i+1, :]).clamp(max=0.0))
            attn_scores = (qc[:, :, i:i+1, :] * kc[:, :, :i+1, :] * d_ij).sum(dim=-1)  # [B, H, i+1]
            o_intra[:, :, i, :] = torch.einsum("bhj,bhjd->bhd", attn_scores, vc[:, :, :i+1, :])

        out[:, :, s:e, :] = (o_inter + o_intra).to(v.dtype)

        # State update at chunk end (safe: g_end - gc <= 0)
        k_dec = kc * torch.exp((g_end - gc).clamp(max=0.0))
        S = torch.exp(g_end.squeeze(2)).unsqueeze(-1) * S + torch.matmul(k_dec.transpose(-2, -1), vc)

    return out
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Fix the `exp(g[i]) / exp(g[j])` overflow trap!** Never divide by `exp(g[j])` directly when implementing intra-chunk GLA: for a fast-forgetting head where `g[j] = -100`, `exp(-g[j]) = +inf` → **`0 * inf = NaN`**! Always compute `exp(g[i] - g[j])` inside sub-chunks (or use `fla.ops.gla.chunk_gla`, which splits chunks into safe sub-tiles in FP32).
- **Initialize `log_alpha` near `0` (slow decay) via temperature `tau`:** Using raw `F.logsigmoid(z)` with `z ~ 0` sets `alpha ~ 0.5`—killing memory half-life to just **1 token** at step 0! Dividing by `tau = 16.0` (or adding a positive bias `+2.0 .. +4.0` before `logsigmoid`) starts training with healthy multi-dozen-token memory horizons.
- **Mandatory per-head `RMSNorm` + output gate:** Unnormalized linear attention outputs swing in norm wildly across sequence length; wrap outputs in `RMSNorm` before multiplying by `silu(W_g x)` and `W_O`.
- **Additive collision limit:** GLA cannot *erase* a single stale value written under key `k` without also decaying all other keys in that channel. When associative recall matters, prefer `gated-deltanet-linear-attention` or `kimi-delta-attention-kda`.

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| `gate_logit_normalizer` (`tau`) | `16.0` | `8.0` to `32.0` | Scales `logsigmoid(z) / tau` so step-0 memory isn't 1 token |
| Low-rank gate dim | `16` | `16` to `64` | Cuts parameter bloat of channel-wise `alpha_t` |
| `chunk_size` | `64` | `32` to `128` | Matches `fla.ops.gla.chunk_gla` SRAM tiling |
| State & `g` dtype | `fp32` | `fp32` | Prevents `exp(g)` underflow/NaN |
| `expand_k` / `expand_v` | `0.5` / `1.0` | Typical GLA config | Saves FLOPs while keeping value capacity wide |

## 100-Step Smoke Test

1. **Extreme decay NaN test:** Inject `log_alpha = -50.0` at token 10 of a random `T = 256` sequence and verify zero `NaN`/`Inf` in forward *and* backward gradients.
2. **Chunk-vs-recurrent parity:** Compare `fla.ops.gla.chunk_gla` against step-by-step `S = S * alpha + k v^T` recurrence over `T = 512`; max error must stay `< 1e-3`.
3. **Effective half-life audit:** Print `-ln(2) / mean(log_alpha)` per head at step 0 and step 100; confirm heads span short (`~5-20` tokens) through long (`~500+` tokens) horizons.

## When NOT to Use

- Frontier 2025-2026 builds where `gated-deltanet-linear-attention` or `kimi-delta-attention-kda` (which build directly on the same `flash-linear-attention` Triton stack!) strictly dominates GLA on associative recall and downstream reasoning at comparable speed.
- Short-context pure text models (`<= 4K`) with no serving KV-cache bottleneck.
