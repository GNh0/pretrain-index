---
id: fused-chunked-cross-entropy
name: Fused Linear Cross-Entropy & Cut Cross-Entropy (CCE / Liger)
hardware_backends: [cuda-ampere-ada]
category: memory-activation-kernels
modalities:
  - text
  - multimodal
era: 2024
summary: "Fuses the final lm_head linear projection directly into the cross-entropy loss in tiled SRAM/chunked blocks without ever materializing the giant [B*S, Vocab] logit tensor in HBM, cutting loss memory from >20 GB down to ~1 MB for large-vocabulary (128K-256K) models."
optimizes:
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - Cut Cross-Entropy
  - CCE
  - Liger Fused Linear Cross-Entropy
  - Chunked Cross-Entropy
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - oom-activation-memory
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - bpe-and-vocab-scaling
    - selective-activation-checkpointing
    - z-loss
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Cut Your Losses in Large-Vocabulary Language Models (Wijmans et al., Apple, ICLR 2025)"
    date: "2024-11"
    scale:
      params_total: "Gemma 2 2B (256K vocab) / Llama 3 8B (128K vocab)"
      precision: "bf16"
    outcome: positive
    metric: "loss_peak_memory"
    delta: "Slashed Gemma 2 2B cross-entropy HBM footprint from ~24 GB down to ~1 MB (99.99% reduction) with zero mathematical approximation and matched or faster step time"
    notes: "Computes target logit and log-sum-exp in SRAM tiles and skips negligible softmax gradient blocks below precision floor."
    source_url: "https://arxiv.org/abs/2411.09009"
    locator: "Section 3-4, Table 1, Figure 1"
  - source_label: "Liger Kernel (Hsu et al., LinkedIn)"
    date: "2024-10"
    scale:
      params_total: "Llama 3 8B / Qwen2 / Gemma"
      precision: "bf16"
    outcome: positive
    metric: "throughput_and_peak_memory"
    delta: "Cut total training HBM by up to 60% and lifted multi-GPU throughput by ~20% via fused Triton RMSNorm, RoPE, SwiGLU, and chunked Linear+CrossEntropy kernels"
    notes: "Drop-in replacement widely adopted in Axolotl, Torchtune, TRL, and custom pre-training loops."
    source_url: "https://arxiv.org/abs/2410.10989"
    locator: "Section 3-4, Figure 1-4"
sources:
  - title: "Cut Your Losses in Large-Vocabulary Language Models"
    url: "https://arxiv.org/abs/2411.09009"
    kind: paper
  - title: "Liger Kernel: Efficient Triton Kernels for LLM Training"
    url: "https://arxiv.org/abs/2410.10989"
    kind: paper
---

## Mechanism

Modern LLMs moved from 32K vocabularies (Llama 2) to **128K–256K vocabularies** (Llama 3, Gemma 2/3, Qwen3). At `B * S = 32,768` tokens and `V = 256,000` in FP32, materializing the output logits `H @ W_lm^T` and its backward gradient consumes `32,768 × 256,000 × 4 bytes × 2 ≈ 67 GB`—more than the entire model weights!

- **Chunked Fused Linear CE (Liger-Kernel):** Slices tokens along `N = B * S` into chunks (e.g., `chunk_size = 4096`), computes forward CE + backward gradients `dH_chunk` and accumulates `dW_lm` in-place per chunk, discarding logits immediately (`O(chunk_size × V)` instead of `O(N × V)`).
- **Cut Cross-Entropy (Apple CCE):** Goes one step further like FlashAttention—tiles over **both** `N` and `V` inside on-chip SRAM to compute exact `logsumexp` and target logit without *ever* writing even a single `[chunk, V]` logit matrix to HBM, and filters out near-zero softmax gradient tiles during backward.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

def chunked_linear_cross_entropy(hidden: torch.Tensor, lm_head_weight: torch.Tensor, targets: torch.Tensor, chunk_size: int = 2048):
    # Memory-saving zero-kernel fallback via per-chunk activation checkpointing
    # (use Apple CCE or Liger Triton/autograd kernel in production for max speed)
    # hidden: [N, D], lm_head_weight: [V, D], targets: [N]
    total_loss = hidden.new_zeros((), dtype=torch.float32)
    valid_tokens = (targets != -100).sum().clamp(min=1)

    def _chunk_ce(h_c: torch.Tensor, w: torch.Tensor, t_c: torch.Tensor) -> torch.Tensor:
        logits_c = F.linear(h_c, w).float()
        return F.cross_entropy(logits_c, t_c, ignore_index=-100, reduction="sum")

    for h_c, t_c in zip(hidden.split(chunk_size, dim=0), targets.split(chunk_size, dim=0)):
        # Checkpointing frees each [chunk_size, V] FP32 logit tensor immediately after forward
        total_loss = total_loss + checkpoint(_chunk_ce, h_c, lm_head_weight, t_c, use_reentrant=False)
    return total_loss / valid_tokens
```

## Hyperparameter Knobs & Safe Defaults

- Keep `z-loss` and `logit-softcapping` **fused inside** the chunked/CCE kernel (both Liger and Apple CCE expose native `z_loss` and `softcap` arguments!).
- Always keep the `logsumexp` reduction in **FP32** even when `hidden` and `lm_head_weight` are BF16.

## 100-Step Smoke Test

- Verify exact numerical equivalence (`|loss_fused - loss_ref| < 1e-4` and `max |dW_lm - dW_lm_ref| < 1e-3`) on a `V = 128K` micro-batch, and confirm `max_memory_allocated()` drops by multiple gigabytes immediately.

## Tradeoffs, Failure Modes & Scale Behavior

- Strictly positive across **every** scale regime with `V >= 50K` (virtually zero downside once verified against a reference FP32 CE).
- When using Tensor Parallelism across the vocabulary (`VocabParallelCrossEntropy`), pair chunking with TP-sharded `V / TP` slices.
