---
id: sparse-video-dit-attention-sta-svg-radial
name: "Hardware-Aware Sparse Video DiT Attention (Sliding Tile / Sparse VideoGen / Radial Attention)"
hardware_backends: [cuda-ampere-ada]
category: video-world-models
modalities:
  - video
  - world-models
era: 2025
summary: "Breaks the quadratic O(N^2) 3D full-attention wall on 30K–100K+ token Video DiTs by exploiting localized 3D energy concentration via tile-aligned 3D sliding windows (STA), dynamic spatial vs. temporal head classification (Sparse VideoGen), or static O(n log n) spatiotemporal energy-decay masks enabling 4x longer video lengths (Radial Attention)."
optimizes:
  - systems-throughput
  - compute-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Sliding Tile Attention
  - STA
  - Sparse VideoGen
  - SVG
  - SVG2
  - Radial Attention
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - downstream-inference
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
  - oom-activation-memory
  - long-context-degradation
edges:
  requires:
    - 3d-full-attention-and-mrope-video
    - flash-attention-training-backward
  synergizes_with:
    - dit-and-mmdit-adaln-zero
    - progressive-resolution-fps-video-curriculum
    - framepack-context-packing-long-video
  conflicts_with: []
  evolved_from:
    - 3d-full-attention-and-mrope-video
    - sliding-window-and-hybrid-local-global-attention
observations:
  - source_label: "Sliding Tile Attention (Zhang et al., 2025)"
    date: "2025-02"
    scale:
      params_total: "HunyuanVideo / Video DiT (100K+ token sequences)"
      precision: "bf16"
    outcome: positive
    metric: "attention_kernel_speedup_and_quality"
    delta: "Aligned 3D sliding windows directly to FlashAttention GPU tile boundaries, achieving strong wall-clock Tensor Core speedups without dropping video quality vs naive token-wise sliding windows"
    notes: "Showed token-wise 3D masks waste massive compute on partially masked tiles."
    source_url: "https://arxiv.org/abs/2502.04507"
    locator: "Section 2-4"
  - source_label: "Sparse VideoGen / SVG2 (Xi et al., UC Berkeley, 2025)"
    date: "2025-02"
    scale:
      params_total: "Video DiTs (CogVideoX / HunyuanVideo / Wan)"
      precision: "bf16"
    outcome: positive
    metric: "training_free_inference_acceleration"
    delta: "Dynamically classified attention heads into spatial vs. temporal sparsity patterns (training-free), and later added semantic-aware token permutation in SVG2 for higher sparsity recovery"
    notes: "Exploited the empirical specialization of Video DiT heads between intra-frame structure and inter-frame tracking."
    source_url: "https://arxiv.org/abs/2502.01776"
    locator: "Section 2-4"
  - source_label: "Radial Attention (Li et al., MIT, 2025)"
    date: "2025-06"
    scale:
      params_total: "Long-video DiTs (Wan / HunyuanVideo / Mochi)"
      precision: "bf16"
    outcome: positive
    metric: "long_video_scaling_and_complexity"
    delta: "Used static O(n log n) spatiotemporal energy-decay attention masks with exponentially shrinking attention windows across temporal distance, enabling up to 4x longer video generation"
    notes: "Works both training-free and with lightweight LoRA adaptation for extended lengths."
    source_url: "https://arxiv.org/abs/2506.19852"
    locator: "Section 2-4"
assumptions:
  relies_on:
    - "Block/tile-aligned 3D token ordering matching FlashAttention SRAM tile sizes (e.g., 64×64 or 128×128)"
    - "Spatiotemporal energy decay in Video DiT attention maps (most attention mass concentrates locally in space/time)"
  why_it_stalled: "Overly aggressive training-free sparsity degrades long-range object permanence and identity consistency across rapid camera pans or cuts unless calibrated per head/layer or lightly LoRA-tuned."
sources:
  - title: "Fast Video Generation with Sliding Tile Attention"
    url: "https://arxiv.org/abs/2502.04507"
    kind: paper
  - title: "Sparse VideoGen: Accelerating Video Diffusion Transformers with Spatial-Temporal Sparsity"
    url: "https://arxiv.org/abs/2502.01776"
    kind: paper
  - title: "Sparse VideoGen2: Accelerate Video Generation with Semantic-Aware Permutation"
    url: "https://arxiv.org/abs/2505.18875"
    kind: paper
  - title: "Radial Attention: O(n log n) Sparse Attention with Energy Decay for Long Video Generation"
    url: "https://arxiv.org/abs/2506.19852"
    kind: paper
---

## Problem & Motivation

Modern Video DiTs with 3D full attention (`3d-full-attention-and-mrope-video`) tokenize 5–20 seconds of HD video into **30K–100K+ tokens**. Attention quickly swallows **>70–85%** of total step latency due to `O(N^2)` scaling. Yet inspecting learned attention maps reveals massive **redundant sparsity**:
- Most tokens attend intensely to a tight 3D neighborhood around themselves (plus occasional distant keyframes).
- Naive **token-wise 3D sliding windows** fail catastrophically on GPUs: every FlashAttention tile ends up partially full of masked positions, destroying Tensor Core occupancy and often running *slower* than dense FlashAttention!

Three complementary block-sparse designs recover near-ideal hardware utilization: **Sliding Tile Attention (STA)**, **Sparse VideoGen (SVG / SVG2)**, and **Radial Attention**.

## Mechanism & Clean-Room Architecture

All three align sparsity strictly to **GPU SRAM tile blocks** (e.g., `B_M = 64/128`, `B_N = 64/128`):

1. **Sliding Tile Attention (STA):** Reorder 3D latent tokens `(T, H, W)` into contiguous **3D tiles** `(t_tile, h_tile, w_tile)` whose flattened volume equals the kernel block size. Each query tile attends *densely* to a local 3D cube of key/value tiles—guaranteeing **100% dense Tensor Core math per kept tile and 0% wasted padding**.
2. **Sparse VideoGen (SVG / SVG2):** Profiles each attention head online over a small sample of queries to classify it as **Spatial** (attends mostly within the same frame `t`) or **Temporal** (attends mostly across frames at the same `(h, w)` coordinates), routing each head to a corresponding block-sparse layout (and in SVG2, permuting tokens semantically before blocking).
3. **Radial Attention (`O(n log n)`):** Models Video DiT attention mass as exponentially decaying with temporal distance `|t_i - t_j|`. Defines a **static diagonal-band mask** where the spatial/token budget decays geometrically with distance—dense near the diagonal (`|Δt| = 0`), halving window density at distance bands `1, 2, 4, 8, ...`—achieving asymptotic `O(N log N)` compute and enabling **4× longer videos**.

```python
import torch

def build_radial_block_mask(num_frames: int, blocks_per_frame: int, device="cuda") -> torch.Tensor:
    """Conceptual static Radial Attention block mask (True = compute full SRAM tile)."""
    total_blocks = num_frames * blocks_per_frame
    b_idx = torch.arange(total_blocks, device=device)
    frame_id = b_idx // blocks_per_frame                                # [B_tot]
    in_frame = b_idx % blocks_per_frame                                 # [B_tot]

    df = (frame_id[:, None] - frame_id[None, :]).abs()                  # temporal distance
    # Band 0 (same frame) is always dense; spatial group size halves geometrically as temporal distance doubles
    keep = (df == 0)
    max_band = int(df.max().item()) if total_blocks > 0 else 0
    band = 1
    while band <= max_band:
        in_band = (df >= band) & (df < 2 * band)
        # Halve kept blocks per row each band (e.g., 16 -> 8 -> 4 -> 2 -> 1 for 16 blocks/frame)
        group_size = max(1, blocks_per_frame // (2 * band))
        keep_far = (in_frame[:, None] // group_size) == (in_frame[None, :] // group_size)
        keep |= (in_band & keep_far)
        band *= 2
    return keep                                                         # [B_tot, B_tot] bool
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Token-Wise Masks Kill MFU:** Using `torch.nn.functional.scaled_dot_product_attention` with a dense boolean `[N, N]` mask gives *zero* FLOP speedup and *extra* memory overhead! You **must** pass block-sparse indices to `FlexAttention` (`block_mask`), Triton, or ThunderKittens/FlashAttention block-sparse kernels (`flex-attention-and-regional-compile`).
- **3D Tile Reordering Requirement (STA):** Standard row-major flattening `[t, h, w]` scatters spatially adjacent 3D neighbors across distant memory addresses. You must physically permute tokens into tile-major order before QKV attention (and un-permute afterward, or keep the entire DiT in tile-major layout!).
- **Long-Range Identity Drop & Camera Cuts:** Training-free sparsity tuned too aggressively (e.g., `>85–90%` sparsity on *all* heads) preserves smooth single-shot motion while breaking object permanence after a subject leaves and re-enters the frame or across hard cuts. Always leave early/high-noise diffusion timesteps or designated "dense sink" layers/text-cross-attention tokens **100% dense**.
- **Text Tokens Always Attend Globally:** Never mask text-conditioning tokens inside MMDiT joint self-attention with a spatial/temporal sliding window; append text tokens to a permanent global prefix/suffix tile visible to all video queries.

## Knobs & Hyperparameters

| Knob | Safe Default | Notes |
| --- | --- | --- |
| `tile_shape` (STA) | Match GPU SRAM block (`64`–`128` toks) | Guarantees dense Tensor Core tile utilization. |
| `dense_warmup_steps` | First `10–25%` denoising steps | Early layout formation benefits heavily from full global attention. |
| `text_token_mask` | Always global / unmasked | Prevents prompt adherence loss in MMDiT joint attention. |
| `target_sparsity` | Calibrate per layer/head | Too aggressive hurts identity across pans and cuts without light LoRA tuning. |
| `lora_adapt` (Radial) | Optional lightweight LoRA | Unlocks clean 4× length extrapolation beyond base training resolution. |

## 100-Step Smoke Test

1. **Kernel Block-Sparsity Verification:** Benchmark wall-clock forward+backward step latency against dense FlashAttention at `N = 32K–64K` tokens—confirm you see real wall-clock speedup (not mask-overhead slowdown!).
2. **Global Text-Token Sanity:** Verify text token rows/columns in your block mask are `100% True` (zero dropped prompt connections).
3. **Quality Check on Moving Subject:** Generate one clip with a subject crossing left-to-right behind an occluder; confirm identity consistency survives the sparse mask.

## When NOT to Use

- **On short/low-resolution video clips (`N < 8K` tokens):** Block-mask construction and indexing overhead erase any speedup over heavily fused dense FlashAttention on short sequences.
- **When you need exact bit-for-bit parity with dense causal training on small world models:** For fixed-memory streaming causal generation (`O(1)` per step regardless of length), combine with or use `framepack-context-packing-long-video`.
