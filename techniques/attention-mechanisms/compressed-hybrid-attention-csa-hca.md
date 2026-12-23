---
id: compressed-hybrid-attention-csa-hca
name: Compressed & Heavily Compressed Hybrid Attention (CSA / HCA / CSA2)
hardware_backends: [cuda-hopper-blackwell]
category: attention-mechanisms
modalities:
  - text
  - multimodal
era: 2026
summary: "Combines Compressed Sparse Attention (block compression + lightning indexer sparse top-k selection) with Heavily Compressed Attention (~128x dense token grouping) for native 1M-context training, extended in CSA2 with cross-layer KV/index reuse, FP4 E2M1 KV caching, and SWA bounded replay."
optimizes:
  - compute-efficiency
  - downstream-inference
  - systems-throughput
evidence_tier: T3_production_adopted
aliases:
  - CSA
  - HCA
  - CSA2
  - DeepSeek-V4 Hybrid Attention
  - SWA Bounded Replay
secondary_categories:
  - low-precision-training
scale_regimes:
  - frontier
scaling_verdict: large-scale-only
trades_off:
  - stability
blast_radius: distributed-kernel
symptoms_addressed:
  - long-context-degradation
  - oom-activation-memory
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - hyper-connections-mhc
    - muon-optimizer
    - nvfp4-fp4-pretraining
    - cross-layer-kv-sharing-yoco-cla
    - indexcache-cross-layer-sparse-index-reuse
  conflicts_with: []
  evolved_from:
    - deepseek-sparse-attention-dsa
    - native-sparse-attention-nsa
    - multi-head-latent-attention
observations:
  - source_label: "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence"
    date: "2026-04"
    scale:
      params_total: "1.6T (Pro) / 284B (Flash)"
      params_active: "49B (Pro) / 13B (Flash)"
      tokens: ">32T"
      seq_len: 1048576
      precision: "fp8"
    outcome: positive
    metric: "native_1m_context_efficiency"
    delta: "Hybridizes CSA (block compression + lightning indexer sparse selection) with HCA (~128x token grouping using dense attention over a heavily shrunk global cache) to scale natively to 1M context across >32T tokens"
    notes: "Shipped alongside mHC and Muon in DeepSeek-V4 Pro and Flash; companion FlashMemory paper analyzes efficient inference memory."
    source_url: "https://arxiv.org/abs/2606.19348"
    locator: "Technical Report Overview"
  - source_label: "DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression"
    date: "2026-09"
    scale:
      params_total: "552B multimodal MoE (CED)"
      params_active: "8B prefill / 16B decode"
      tokens: "45T"
      seq_len: 1048576
      precision: "fp4"
    outcome: positive
    metric: "hbm_kv_cache_bytes_per_token"
    delta: "890 bytes/token global HBM KV cache (~1/4 of V4-Flash); persistent SSD/host KV ~1/8 of V4-Flash via SWA Bounded Replay"
    notes: "CSA2 combines static cross-layer KV & top-k index reuse (Full, Reindex, Reuse) with FP4 E2M1 KV caching (one E4M3 scale per 16 channels) and Causal Encoder-Decoder (CED) prefill/decode asymmetry (8B/16B active)."
    source_url: "https://arxiv.org/abs/2609.19969"
    locator: "Abstract, submitted 2026-09-17"
assumptions:
  relies_on:
    - "Custom sparse block-gather attention kernels and quantized KV cache kernels (FP4 E2M1 with block-16 E4M3 scales)."
    - "Careful static assignment of Full / Reindex / Reuse layer modes so fine-grained retrieval heads are not starved."
  why_it_stalled: "Even with MLA compression and DSA top-k selection, serving 1M-context KV caches and running per-layer lightning indexers consumes substantial HBM capacity and memory bandwidth."
sources:
  - title: "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence"
    url: "https://arxiv.org/abs/2606.19348"
    kind: report
  - title: "DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression"
    url: "https://arxiv.org/abs/2609.19969"
    kind: report
  - title: "FlashMemory-DeepSeek-V4: Lightning Index Ultra-Long Context via Lookahead Sparse Attention"
    url: "https://arxiv.org/abs/2606.09079"
    kind: paper
  - title: "DeepSeek-V4 Hugging Face Collection"
    url: "https://huggingface.co/collections/deepseek-ai/deepseek-v4"
    kind: repository
---

## Mechanism

DeepSeek's sparse attention lineage progresses from `NSA` (hierarchical trainable sparsity) → `DSA` (FP8 ReLU lightning indexer selecting top-`k` latent KV tokens) → **`CSA` + `HCA`** (DeepSeek-V4) → **`CSA2`** (DeepSeek-V4.1-Flash):

1. **Compressed Sparse Attention (`CSA`):** Compresses token blocks into compact representations and applies a lightweight **lightning indexer** to dynamically retrieve only the top-`k` relevant KV blocks/entries for each query, preserving high-precision needle-in-a-haystack retrieval at `1M` context.
2. **Heavily Compressed Attention (`HCA`):** Groups approximately **`128` contiguous tokens** into a single global summary representation. Because the resulting sequence is shrunk by `~128x` (even `1M` tokens collapse to `~8K` entries), `HCA` drops sparse indexing completely and runs exact **dense attention** over the ultra-compact global cache.
3. **`CSA2` Static Cross-Layer Reuse (V4.1-Flash):** Assigns each attention layer one of three static roles:
   - **`Full`:** Computes fresh KV cache and fresh top-`k` sparse indices.
   - **`Reindex`:** Reuses an earlier layer's KV cache but computes a fresh lightning-indexer top-`k` selection tailored to the current layer's queries.
   - **`Reuse`:** Reuses both the KV cache and the top-`k` sparse indices from its paired producer layer, cutting both KV HBM footprint and indexer compute.
4. **FP4 `E2M1` KV Cache + `SWA` Bounded Replay:** Stores compressed KV states in **FP4 `E2M1`** with one **`E4M3` micro-scale per 16 channels**, and reconstructs persistent sliding-window attention (SWA) states on demand by replaying only the most recent `n_win` tokens—driving HBM KV cache down to **890 bytes/token** (~`1/4` of V4-Flash; persistent KV `~1/8`).

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn.functional as F

def hca_dense_over_compressed(
    q: torch.Tensor,         # [B, H, T, D]
    k: torch.Tensor,         # [B, H, T, D]
    v: torch.Tensor,         # [B, H, T, D]
    group_size: int = 128,
) -> torch.Tensor:
    B, H, T, D = k.shape
    pad = (group_size - T % group_size) % group_size
    if pad:
        k = F.pad(k, (0, 0, 0, pad))
        v = F.pad(v, (0, 0, 0, pad))
    T_pad = k.shape[2]
    n_groups = T_pad // group_size
    # Heavy compression (~128x) via block pooling/projection (learned compressor in production)
    k_comp = k.view(B, H, n_groups, group_size, D).mean(dim=3)  # [B, H, T/128, D]
    v_comp = v.view(B, H, n_groups, group_size, D).mean(dim=3)
    # Strictly causal block mask: query token t only sees completed groups strictly <= t
    t_idx = torch.arange(T, device=q.device).unsqueeze(1)
    g_end = (torch.arange(n_groups, device=q.device) + 1) * group_size - 1
    mask = g_end.unsqueeze(0) <= t_idx  # [T, n_groups]
    has_completed = mask.any(dim=-1)  # False for t < group_size - 1
    # Avoid NaN in softmax on rows with no completed group; zero out their HCA output afterward
    safe_mask = mask.clone()
    safe_mask[~has_completed, 0] = True
    out = F.scaled_dot_product_attention(q, k_comp, v_comp, attn_mask=safe_mask)
    return torch.where(has_completed.view(1, 1, T, 1), out, torch.zeros_like(out))

def csa2_layer_dispatch(mode: str, q, k_self, v_self, indexer, shared_kv, shared_idx):
    if mode == "full":
        idx = indexer(q, k_self)
        return (k_self, v_self), idx
    elif mode == "reindex":
        k_ref, v_ref = shared_kv
        idx = indexer(q, k_ref)
        return shared_kv, idx
    elif mode == "reuse":
        return shared_kv, shared_idx
    raise ValueError(f"Unknown CSA2 mode: {mode}")
```

## Hyperparameter Knobs & Safe Defaults

- **`HCA` compression factor:** `~128x` token grouping turns `1M` context into `~8K` dense keys, keeping attention `O(T * T/128)` trivially fast while retaining global gist.
- **`CSA2` layer mode schedule:** Anchor early, middle, and final blocks with `Full` modes; interleave `Reindex` where query routing shifts rapidly and `Reuse` across adjacent layers with high attention-map overlap.
- **KV quantization format:** `E2M1` (`FP4`) values paired with one `E4M3` scale per `16` channels (aligning with Blackwell-class microscaling layouts).
- **`SWA` bounded replay:** Store only checkpoints / persistent compressed cache and replay the trailing `n_win` tokens when reconstructing exact sliding-window states.

## 100-Step Smoke Test

- Compare `CSA2` `Reuse` vs `Full` layer top-`k` index overlap (Jaccard similarity) over long synthetic sequences (`>=32K`); abnormally low overlap (`<0.2`) indicates overly aggressive `Reuse` placement.
- Quantize-and-dequantize a synthetic KV tensor in `E2M1` (block-16 `E4M3` scale) and assert attention output cosine similarity vs BF16 KV remains high (`>0.99`) across `100` steps.
- Confirm strict causal masking in `HCA` so token `t` never reads compressed blocks containing tokens `> t` (zero future leakage check via random suffix perturbation).

## Tradeoffs, Failure Modes & Scale Behavior

- **Long-context precision:** Aggressive `FP4` KV quantization or too many consecutive `Reuse` layers can erode exact multi-needle copying if too few `Full` / `Reindex` layers remain.
- **Compute crossover:** `HCA` and sparse `CSA` add indexing and compressor complexity; at short context (`<=8K`) or small model scales (`<1B`), standard FlashAttention or `MLA` alone is simpler and faster.
- **Kernel complexity:** Achieving the `890 bytes/token` HBM target requires fused block-gather + `FP4` dequant + `SWA` replay kernels tightly coupled to the serving engine.
