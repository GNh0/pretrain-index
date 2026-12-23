---
id: lightning-attention-linear
name: "Lightning Attention (IO-Aware Linear Attention at Frontier Scale)"
hardware_backends: [cuda-ampere-ada]
category: subquadratic-hybrids
modalities:
  - text
  - multimodal
era: 2024
summary: "Splits decaying linear attention into IO-aware intra-block quadratic matmuls in SRAM and inter-block decaying linear recurrences with fixed per-head slopes, enabling MiniMax-01 (456B MoE) to interleave 7 Lightning Attention layers per 1 full softmax layer and train natively to 1M context (4M extrapolation)."
optimizes:
  - systems-throughput
  - downstream-inference
evidence_tier: T3_production_adopted
aliases:
  - Lightning Attention
  - Lightning Attention-2
  - MiniMax-01 Linear Attention
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - sample-efficiency
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
  - oom-activation-memory
  - long-context-degradation
edges:
  requires: []
  synergizes_with:
    - hybrid-ssm-transformer-interleaving
    - fine-grained-and-shared-experts-moe
    - rope-and-context-extension
  conflicts_with: []
  evolved_from:
    - gated-linear-attention-gla
observations:
  - source_label: "MiniMax-01: Scaling Foundation Models with Lightning Attention (MiniMax, 2025)"
    date: "2025-01"
    scale:
      params_total: "456B MoE (45.9B active)"
      tokens: "11.4T+"
      seq_len: "1M train -> 4M extrapolation"
      precision: "bf16/fp8"
    outcome: positive
    metric: "frontier_million_context_throughput_and_quality"
    delta: "Matched frontier dense/MoE softmax Transformers on general and long-context benchmarks while interleaving 7 Lightning Attention layers : 1 full softmax layer (87.5% linear layers), unlocking linear-time 1M-token training and 4M extrapolation"
    notes: "Used fixed per-head exponential decay slopes (similar to ALiBi/RetNet) rather than input-dependent forget gates, maximizing kernel simplicity and Tensor Core utilization at 456B scale."
    source_url: "https://arxiv.org/abs/2501.08313"
    locator: "Section 2-4, Figure 1-6, Table 1-4"
assumptions:
  relies_on:
    - "Periodic interleaving of full softmax attention layers (e.g., 1 every 8 layers) to supply exact associative recall"
    - "FP32 recurrent state accumulator across blocks to prevent exponential decay underflow/precision drift at 1M context"
    - "Custom IO-aware Triton/CUDA intra-block + inter-block chunked kernel"
  why_it_stalled: "Pure fixed-decay linear attention struggles with targeted key-value overwrite and verbatim copying relative to delta-rule hybrids (Gated DeltaNet, KDA), so later 2025-2026 frontier hybrids mostly adopted data-dependent gating + delta updates while keeping Lightning's chunked IO-aware interleaving blueprint."
sources:
  - title: "Lightning Attention-2: A Free Lunch for Handling Unlimited Sequence Lengths in Large Language Models"
    url: "https://arxiv.org/abs/2401.04658"
    kind: paper
  - title: "MiniMax-01: Scaling Foundation Models with Lightning Attention"
    url: "https://arxiv.org/abs/2501.08313"
    kind: paper
---

## Problem & Motivation

Classical causal linear attention `y_t = sum_{j<=t} q_t^T (k_j v_j^T)` has `O(T d^2)` complexity in theory, yet historically ran **slower** than FlashAttention-2 on GPUs because maintaining the running state matrix `S_t` serially per token destroys Tensor Core utilization and floods HBM with sequential reads/writes.

**Lightning Attention** (deployed at 456B frontier scale in **MiniMax-01**) fixes the hardware bottleneck by splitting the sequence into SRAM-sized chunks (`B = 256` tokens) and processing **intra-block** interactions via standard masked Tensor Core matmuls while passing only a decaying summary state `KV` **inter-block**.

## Mechanism & Clean-Room Architecture

Each head `h` uses a **fixed**, layer- and head-specific positive decay rate `lambda_h > 0` (decay factor `gamma_h = exp(-lambda_h)` per token, analogous to static ALiBi slopes). For chunk `t` covering tokens `[(t-1)B, tB)`:
1. **Intra-block term (parallel quadratic matmul in SRAM):**
   `O_intra = ((Q_t K_t^T) * M_decay) V_t`
   where `M_decay[i, j] = exp(-lambda_h * (i - j))` for `i >= j` and `0` otherwise.
2. **Inter-block term (linear recurrence across chunks):**
   `O_inter = (Lambda_q Q_t) KV_{t-1}`
   where `Lambda_q[i] = exp(-lambda_h * (i + 1))`.
3. **Output & State Update (strictly in FP32 for `KV`):**
   `O_t = O_intra + O_inter`
   `KV_t = exp(-lambda_h * B) * KV_{t-1} + (Lambda_k K_t)^T V_t`
   where `Lambda_k[i] = exp(-lambda_h * (B - i - 1))`.

```python
import torch

def lightning_attention_chunked_ref(
    q: torch.Tensor,         # [B, H, T, D]
    k: torch.Tensor,         # [B, H, T, D]
    v: torch.Tensor,         # [B, H, T, D]
    slopes: torch.Tensor,    # [H] positive decay rates lambda_h > 0
    block_size: int = 256,
) -> torch.Tensor:
    """Clean-room chunked Lightning Attention reference (keeps KV state in FP32).
    Note: omits feature-map nonlinearity; MiniMax-01 applies SiLU to Q/K and GroupNorm + output gate.
    """
    B, H, T, D = q.shape
    num_chunks = (T + block_size - 1) // block_size
    out = torch.empty_like(v)

    idx = torch.arange(block_size, device=q.device, dtype=torch.float32)
    rel = idx.unsqueeze(1) - idx.unsqueeze(0)  # [C, C]
    causal = rel >= 0
    # Intra-block decay mask: [H, C, C]
    mask_full = torch.exp(-slopes.view(H, 1, 1) * rel.clamp_min(0).unsqueeze(0)) * causal.unsqueeze(0)
    lam_q_full = torch.exp(-slopes.view(H, 1) * (idx + 1.0).unsqueeze(0))            # [H, C]

    kv_state = torch.zeros((B, H, D, D), device=q.device, dtype=torch.float32)
    for c in range(num_chunks):
        s, e = c * block_size, min((c + 1) * block_size, T)
        C = e - s
        qc = q[:, :, s:e, :].float()
        kc = k[:, :, s:e, :].float()
        vc = v[:, :, s:e, :].float()

        # 1. Intra-block masked matmul
        qk = torch.matmul(qc, kc.transpose(-2, -1)) * mask_full[:, :C, :C].unsqueeze(0)
        o_intra = torch.matmul(qk, vc)

        # 2. Inter-block read from decaying KV state
        lq = lam_q_full[:, :C].view(1, H, C, 1)
        o_inter = torch.matmul(qc * lq, kv_state)
        out[:, :, s:e, :] = (o_intra + o_inter).to(v.dtype)

        # 3. Inter-block state update in FP32
        decay_blk = torch.exp(-slopes * C).view(1, H, 1, 1)
        lk = torch.exp(-slopes.view(H, 1) * (C - 1.0 - idx[:C]).unsqueeze(0)).view(1, H, C, 1)
        kv_state = decay_blk * kv_state + torch.matmul((kc * lk).transpose(-2, -1), vc)

    return out
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Mandatory softmax interleaving (7:1 ratio):** Pure Lightning Attention degrades noticeably on exact verbatim recall (multi-needle copy, dense key-value lookup). Always interleave full softmax layers (MiniMax-01 uses **1 full softmax layer every 8 layers**, i.e., 7:1).
- **Mandatory per-head GroupNorm + SiLU output gate:** Like most unnormalized linear attention variants (no softmax denominator!), raw `Q (K^T V)` magnitudes drift wildly across layers and sequence positions. Normalize the output per head (`GroupNorm`/`RMSNorm`) and multiply by a SiLU output gate `silu(W_g x)` before `W_O`!
- **FP32 `KV` state accumulation:** Running `kv_state` in BF16 silently stalls learning on slow-decay heads over 100K–1M tokens because small incremental token updates underflow relative to the accumulated state norm.
- **No `RoPE` on Lightning layers:** Static exponential decay already encodes relative recency; adding RoPE inside fixed-decay linear attention hurts stability without helping recall (keep RoPE on the interleaved softmax layers).
- **Slope range tuning:** If slopes are too large, all heads become purely local sliding filters; too small, and the state saturates with stale noise across long documents. Use geometric slopes across heads, carefully respecting TP rank indexing!

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| Hybrid ratio | `7 Lightning : 1 Softmax` | `3:1` to `7:1` | Softmax layers handle exact retrieval |
| `block_size` | `256` | `128` to `512` | Matches GPU SRAM tile efficiency |
| `kv_state` precision | `fp32` | `fp32` | Required at 100K–1M context |
| Output norm & gate | `RMSNorm` + `SiLU` gate | Mandatory | Stabilizes unnormalized linear attention outputs |
| Decay slopes | Fixed geometric per head | TP-sliced globally | Zero extra gate parameters |

## 100-Step Smoke Test

1. **Chunk-size invariance:** Verify output at `block_size = 64` matches `block_size = 256` within `< 1e-4` in FP32.
2. **State norm monitoring:** Log `||kv_state||_F` across a 16K sequence; it should plateau cleanly rather than growing linearly or diverging.
3. **TP-rank slope audit:** Confirm global head slopes are distinct across TP ranks (not duplicated!).

## When NOT to Use

- Short-context runs (`<= 8K`) where pure FlashAttention-3/4 is simpler, higher quality per token, and equally fast.
- Tasks demanding maximum per-parameter associative recall inside linear layers—prefer `kimi-delta-attention-kda` or `gated-deltanet-linear-attention` (which add targeted delta-rule overwrite).
