---
id: 3d-full-attention-and-mrope-video
name: 3D Full Spatiotemporal Attention & Factorized 3D RoPE for Video DiTs
hardware_backends: [cuda-ampere-ada, cuda-hopper-blackwell]
category: video-world-models
modalities:
  - video
  - world-models
  - multimodal
era: 2024
summary: "Replaces legacy factorized spatial-then-temporal video attention (which suffers from motion flicker and weak 3D consistency) with full 3D spatiotemporal self-attention + 3D factorized RoPE + QK-Norm, scaled across 30K-100K video tokens via Ulysses/Ring Context Parallelism."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - 3D Full Attention
  - 3D RoPE
  - Spatiotemporal Video DiT
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: distributed-kernel
symptoms_addressed:
  - oom-activation-memory
  - low-mfu
  - logit-explosion
edges:
  requires:
    - causal-3d-spatiotemporal-vae
    - flash-attention-training-backward
  synergizes_with:
    - dit-and-mmdit-adaln-zero
    - context-parallelism-ring-ulysses
    - qk-norm
    - rope-and-context-extension
  conflicts_with: []
  evolved_from:
    - dit-and-mmdit-adaln-zero
observations:
  - source_label: "CogVideoX (Yang et al., Zhipu, ICLR 2025)"
    date: "2024-08"
    scale:
      params_total: "2B & 5B 3D-Full-Attention Expert Transformer"
      precision: "bf16"
    outcome: positive
    metric: "motion_coherence_and_3d_consistency"
    delta: "Replacing factorized 2D+1D attention with unified 3D Full Attention + Expert AdaLN + 3D RoPE eliminated temporal flickering and unlocked large continuous camera & object motions"
    notes: "Factorized spatial-then-temporal attention forces a moving object across pixel (x,y) at t to hop through stationary spatial anchors at t+1, breaking fast motion!"
    source_url: "https://arxiv.org/abs/2408.06072"
    locator: "Section 3.2, Table 1-2"
  - source_label: "HunyuanVideo (13B, Tencent 2024) & Wan 2.1 (14B, Alibaba 2025)"
    date: "2025-03"
    scale:
      params_total: "13B-14B Video DiT/MMDiT (480p-720p)"
      precision: "bf16/fp8"
    outcome: positive
    metric: "vbench_and_human_preference"
    delta: "Standardized on 3D Full Attention + 3D factorized RoPE + QK-Norm + Sequence/Context Parallelism (Ulysses/Ring), decisively outperforming factorized spatial-temporal baselines at 10B+ scale"
    notes: "Because 720p x 5s yields ~40K-80K visual tokens, Ulysses/Ring Context Parallelism + FlashAttention-3 are mandatory to train 3D Full Attention efficiently."
    source_url: "https://arxiv.org/abs/2503.20314"
    locator: "Section 3.2, Figure 3-4"
sources:
  - title: "CogVideoX: Text-to-Video Diffusion Models with An Expert Transformer"
    url: "https://arxiv.org/abs/2408.06072"
    kind: paper
  - title: "HunyuanVideo: A Systematic Framework For Large Video Generative Models"
    url: "https://arxiv.org/abs/2412.03603"
    kind: report
  - title: "Wan: Open and Advanced Large-Scale Video Generative Models"
    url: "https://arxiv.org/abs/2503.20314"
    kind: report
---

## Mechanism

Early video models (2022–2023) separated 2D spatial attention (`H × W`) from 1D temporal attention (`T` at fixed `(y, x)`) to dodge `O((T*H*W)^2)` cost. That structural assumption breaks immediately whenever a camera pans or an object moves rapidly across the frame—because pixel `(y, x)` at frame `t + 1` is no longer the same object!

**3D Full Spatiotemporal Attention + 3D RoPE** flattens all `[T_lat, H_lat/p, W_lat/p]` spatiotemporal patches into one unified sequence so every patch at `(t, y, x)` attends directly to every other patch at `(t', y', x')`:
- **3D Factorized RoPE:** Splits each attention head dimension `d_head` (e.g., `128`) into three disjoint rotary subspaces: `(d_t, d_h, d_w)` (e.g., `(16, 56, 56)` or `(44, 42, 42)` — giving slightly more frequencies to spatial height/width than short temporal lengths!) applied strictly in FP32 (`rope-and-context-extension`).
- **Systems Unlock:** Pair with `flash-attention-training-backward` (FA3) + `context-parallelism-ring-ulysses` (Ulysses intra-node All-to-All across 8 GPUs fits 80K-token 720p videos effortlessly!) + `qk-norm` (prevents massive logit spikes when stepping from 256p → 720p!).

## Minimal Clean-Room Pseudocode

```python
import torch

def build_3d_video_coords(T: int, H: int, W: int, device="cuda"):
    # Returns [T*H*W, 3] integer (t, y, x) coordinates for 3D factorized RoPE
    gt, gy, gx = torch.meshgrid(
        torch.arange(T, device=device),
        torch.arange(H, device=device),
        torch.arange(W, device=device),
        indexing="ij",
    )
    return torch.stack([gt.reshape(-1), gy.reshape(-1), gx.reshape(-1)], dim=-1)
```

## Hyperparameter Knobs & Safe Defaults

- **3D RoPE axis split (`d_head = 128`):** Allocate `(d_t = 16–44, d_h = 42–56, d_w = 42–56)` (must be even integers summing to `d_head`); HunyuanVideo uses `(16, 56, 56)` and Wan 2.1 uses `(44, 42, 42)`.
- **Text token position offset:** Assign text tokens position `(0, 0, 0)` (or keep text in separate cross-attention as in Wan 2.1) so variable caption lengths never shift visual 3D coordinates!

## 100-Step Smoke Test

- Verify **aspect-ratio and temporal invariance** by passing a `1`-frame image (`T = 1`) and a `21`-frame video (`T = 21`) through the exact same 3D RoPE + FlashAttention block with `qk-norm`, and confirm `context-parallelism-ring-ulysses` matches `CP = 1` logits within `< 1e-3`.

## Tradeoffs, Failure Modes & Scale Behavior

- `O((T*H*W)^2)` attention dominates FLOPs above `~30K` tokens (`720p–1080p` long clips), motivating `progressive-resolution-fps-video-curriculum` (spend 70% of pre-training FLOPs at `192p–256p`!) and emerging 3D block-sparse attention (`native-sparse-attention-nsa` / Radial/SLA video sparse attention) at `>64K` tokens.
