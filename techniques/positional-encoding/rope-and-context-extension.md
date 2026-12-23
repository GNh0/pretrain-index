---
id: rope-and-context-extension
name: Rotary Position Embedding (RoPE) & Long-Context Scaling (ABF / YaRN)
category: positional-encoding
modalities:
  - text
  - vision
  - video
  - audio
  - multimodal
era: 2021
summary: "Rotates query and key pairs using position-dependent angles. Changing frequencies or attention temperature for longer contexts requires validation at short and long distances."
optimizes:
  - downstream-inference
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - RoPE
  - YaRN
  - ABF RoPE
  - RoPE Base Scaling
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: [systems-throughput]
step_overhead: low
blast_radius: local-module
symptoms_addressed:
  - long-context-degradation
edges:
  requires: []
  synergizes_with:
    - grouped-query-attention
    - multi-head-latent-attention
    - qk-norm
  conflicts_with:
    - absolute-sinusoidal-and-learned-pe
    - alibi-linear-position-biases
    - t5-relative-position-bias
  evolved_from: []
observations:
  - source_label: "RoFormer (Su et al.)"
    date: "2021-04"
    scale:
      params_total: "110M-340M+"
      precision: "fp32/fp16"
    outcome: positive
    metric: "perplexity_and_length_generalization"
    delta: "Outperformed learned and sinusoidal absolute positional embeddings while remaining compatible with linear-memory attention"
    notes: "Became the near-universal positional encoding backbone of 2022-2026 LLMs and 2D/3D multimodal transformers (mRoPE)."
    source_url: "https://arxiv.org/abs/2104.09864"
    locator: "Section 3-4, Table 1-3"
  - source_label: "YaRN: Efficient Context Window Extension (Peng et al.)"
    date: "2023-08"
    scale:
      params_total: "7B / 13B Llama 2"
      seq_len: 131072
      precision: "bf16"
    outcome: positive
    metric: "long_context_perplexity"
    delta: "Extended 4K base models to 64K-128K using 10x fewer tokens than naive position interpolation by partitioning high vs low frequencies and scaling attention temperature"
    notes: "Adopted inside DeepSeek-V2/V3 (with MLA decoupled RoPE) and modded-nanogpt's progressive window warmup."
    source_url: "https://arxiv.org/abs/2309.00071"
    locator: "Section 3-4, Table 1-2"
  - source_label: "The Llama 3 Herd of Models (Meta)"
    date: "2024-07"
    scale:
      params_total: "8B / 70B / 405B"
      tokens: "15.6T"
      seq_len: 131072
      precision: "bf16"
    outcome: positive
    metric: "long_context_retrieval"
    delta: "Raised RoPE base theta from 10,000 to 500,000 (plus staged context extension 8K -> 128K over ~800B tokens) achieving near-100% 128K needle-in-a-haystack retrieval"
    notes: "Demonstrated that raising theta early (or in staged mid-training) avoids out-of-distribution rotation angles at long distances."
    source_url: "https://arxiv.org/abs/2407.21783"
    locator: "Section 3.4"
sources:
  - title: "RoFormer: Enhanced Transformer with Rotary Position Embedding"
    url: "https://arxiv.org/abs/2104.09864"
    kind: paper
  - title: "YaRN: Efficient Context Window Extension of Large Language Models"
    url: "https://arxiv.org/abs/2309.00071"
    kind: paper
  - title: "The Llama 3 Herd of Models"
    url: "https://arxiv.org/abs/2407.21783"
    kind: report
---

## Mechanism

Rotating query and key feature pairs at positions `m` and `n` makes the rotational part of the dot product depend on `n - m`. A larger base slows lower-frequency pairs. YaRN additionally adjusts frequency bands and attention temperature. The example implements plain interleaved RoPE with a configurable base.

## Minimal Clean-Room Pseudocode

```python
import torch

def build_rope_cache(length, head_dim, base=10000.0, device=None):
    if length < 1 or head_dim < 2 or head_dim % 2 or base <= 0:
        raise ValueError("Expected a positive length, even rotary width and positive base")
    pairs = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
    pos = torch.arange(length, device=device, dtype=torch.float32)
    phase = torch.outer(pos, base ** (-pairs / head_dim))
    return phase.cos(), phase.sin()

def apply_rope(x, cache, offset=0):
    # [batch, sequence, heads, head_dim], consecutive positions
    cos, sin = cache
    end = offset + x.size(1)
    if offset < 0 or end > len(cos) or x.size(-1) != 2 * cos.size(1):
        raise ValueError("Rotary cache does not cover this input")
    c, s = (table[None, offset:end, None, :].to(x.dtype) for table in cache)
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)
```

## Practitioner Gotchas

Precompute `cos` and `sin` once per device, base, scaling policy and rotary width. Share across layers and slice by position. Recomputing trigonometry each step wastes work. The two FP32 tables together cost `4 * length * head_dim` bytes. Build outside reduced-precision autocast and beware that `model.to(dtype=...)` also casts floating buffers. BF16 positions lose consecutive integers above 256.

Apply to Q and K before attention. Offset new tokens by their actual cached length and never rotate cached keys twice. For packed batches with nonconsecutive positions gather by explicit position IDs and separately enforce document masks. Match the checkpoint's adjacent-pair or split-half convention.

## Hyperparameter Knobs & Safe Defaults

Preserve pretrained frequencies initially. Rebuild tables and invalidate incompatible KV caches after a change. Test longer contexts alongside short-context loss. Increasing the base alone cannot guarantee retrieval at an arbitrary distance.

## 100-Step Smoke Test

Check FP32 norm preservation for unscaled rotations and compare a suffix using `offset` with the same slice of a full rotation. Test a context just beyond the cached length and confirm it fails or rebuilds safely.

## When NOT to Use

Avoid changing a pretrained rotary convention without converting Q/K weights. If full tables exceed memory, build blocks by absolute position or use a fused implementation verified against this reference.
