---
id: gated-deltanet-linear-attention
name: Gated DeltaNet (Gated Linear Attention with Delta-Rule State Updates)
hardware_backends: [hardware-agnostic, cuda-ampere-ada]
category: subquadratic-hybrids
modalities:
  - text
  - multimodal
era: 2024
summary: "Combines Mamba-2's data-dependent exponential forget gate with DeltaNet's Householder/delta-rule targeted key-value overwrite so the recurrent matrix state can both erase stale context rapidly and edit specific memory associations cleanly."
optimizes:
  - sample-efficiency
  - systems-throughput
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Gated DeltaNet
  - GDN
  - Delta Rule Linear Attention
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
    - hybrid-ssm-transformer-interleaving
    - gated-attention
    - qk-norm
    - kda-plus-symmetric-delta-gates
  conflicts_with: []
  evolved_from:
    - mamba-2-structured-state-space
    - gated-linear-attention-gla
observations:
  - source_label: "Gated Delta Networks (Yang, Kautz & Hatamizadeh, ICLR 2025)"
    date: "2024-12"
    scale:
      params_total: "340M-1.3B"
      tokens: "15B-100B"
      precision: "bf16"
    outcome: positive
    metric: "perplexity_and_in_context_recall"
    delta: "Outperformed both Mamba-2 and vanilla DeltaNet across language modeling, commonsense reasoning, and synthetic MQAR/recall benchmarks; hybrid Gated DeltaNet + selective attention beat pure Transformers on long-context recall"
    notes: "Uses WY-representation chunkwise parallelization (available in fla-org/flash-linear-attention) to run efficiently on Tensor Cores."
    source_url: "https://arxiv.org/abs/2412.06464"
    locator: "Section 3-5, Table 1-4"
  - source_label: "Qwen3-Next (Alibaba Qwen, 2025)"
    date: "2025-09"
    scale:
      params_total: "80B MoE (3B active)"
      tokens: "15T"
      seq_len: 262144
      precision: "bf16"
    outcome: positive
    metric: "frontier_production_adoption_and_throughput"
    delta: "Adopted Gated DeltaNet in a 3:1 hybrid with gated full attention across an 80B-A3B MoE trained on 15T tokens with native 256K context"
    source_url: "https://huggingface.co/collections/Qwen/qwen3-next"
    locator: "Qwen3-Next collection and architecture overview"
  - source_label: "Minima: Why Gated DeltaNet Survives 4-Bit Quantization (Kozyrev & Maiboroda, 2026)"
    date: "2026-09"
    scale:
      params_total: "27B hybrid (Qwen3.8-27B: 48 GDN + 16 attention layers)"
      seq_len: 65536
      precision: "nvfp4 (W4A4 on all 496 linear layers)"
    outcome: positive
    metric: "quantization_resilience_and_prefill"
    delta: "Matched BF16 within seed noise across 4K/32K ppl, MMLU-Pro, GSM8K, AIME'25, GPQA-Diamond, LiveCodeBench, and 64K RULER (5-task avg -0.52) at 17.5 GiB and +14-19% prefill speedup"
    notes: "Delta-rule overwrites keep injected noise at a flat plateau over 32K tokens and forget state impulses within hundreds of steps; softplus/exp and sigmoid compress ~11% gate GEMM error to ~2% output error. Also see kda-plus-symmetric-delta-gates for the GDN-2 long-context instability fix."
    source_url: "https://arxiv.org/abs/2609.04098"
    locator: "Abstract, submitted 2026-09-03"
sources:
  - title: "Gated Delta Networks: Improving Mamba2 with Delta Rule"
    url: "https://arxiv.org/abs/2412.06464"
    kind: paper
  - title: "flash-linear-attention (fla-org)"
    url: "https://github.com/fla-org/flash-linear-attention"
    kind: repository
  - title: "Qwen3-Next Hugging Face Collection"
    url: "https://huggingface.co/collections/Qwen/qwen3-next"
    kind: repository
  - title: "Why Gated DeltaNet Survives 4-Bit Quantization: NVFP4 W4A4 for the Recurrent Half of a Hybrid 27B LLM"
    url: "https://arxiv.org/abs/2609.04098"
    kind: paper
  - title: "KDA+: Understanding and Mitigating Recurrent State Instability"
    url: "https://arxiv.org/abs/2611.34051"
    kind: paper
---

## Mechanism

Additive linear attention and `mamba-2-structured-state-space` only *decay* and *add* to their matrix state `S_t = alpha_t S_{t-1} + v_t k_t^T`, causing key collisions to pile up as noise. Vanilla DeltaNet fixes collisions via an online error-correcting write (`S_t = S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T`), but cannot rapidly wipe outdated document segments. **Gated DeltaNet** fuses both mechanisms into a single clean recurrence (written with `S_t in R^{D_v x D_k}` below; the reference snippet uses the equivalent transposed layout `S_t^T in R^{D_k x D_v}`):

```
S_t = S_{t-1} * (alpha_t * (I - beta_t * k_t k_t^T)) + beta_t * v_t k_t^T
```

Here `alpha_t ∈ (0, 1)` performs fast global memory erasure, while `beta_t ∈ (0, 1)` and L2-normalized keys `k_t` perform targeted "erase-old-value, write-new-value" updates along direction `k_t`. Using the **WY representation** for products of Householder matrices, training parallelizes cleanly over chunks on Tensor Cores.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn.functional as F

def gated_deltanet_step(S: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor):
    # S: [B, H, D_k, D_v] (transpose of the S_t in R^{D_v x D_k} equation above: (I - beta k k^T)(alpha S) + beta k v^T)
    # L2-normalize q, k for Householder stability (||k|| = 1)
    q = F.normalize(q.float(), p=2, dim=-1)
    k = F.normalize(k.float(), p=2, dim=-1)
    S = S * alpha[..., None, None]                         # Global decay
    old_v = torch.einsum("bhkv,bhk->bhv", S, k)            # Read current association for key k
    delta_v = (v.float() - old_v) * beta[..., None]        # Targeted error-correcting write
    S = S + torch.einsum("bhk,bhv->bhkv", k, delta_v)
    y = torch.einsum("bhkv,bhk->bhv", S, q)
    return y.to(v.dtype), S
```

## Hyperparameter Knobs & Safe Defaults

- **Mandatory L2 key normalization:** Always L2-normalize `k_t` (`||k_t||_2 = 1`) before the delta update; if `||k_t|| > 1` with `beta_t > 0`, the Householder factor `(I - beta k k^T)` loses stability and blows up the recurrent state!
- **Short depthwise conv1d (`kernel_size=4`):** Apply lightweight causal conv1d + SiLU on `Q, K, V` projections (standard in Mamba-2 / GDN / Qwen3-Next) to capture local n-gram shifts before the linear recurrence.
- **Production interleaving:** Pair **3 Gated DeltaNet layers : 1 Full Softmax Attention layer** (the `Qwen3-Next` hybrid ratio) to combine linear-time throughput with exact long-range copy/retrieval.

## 100-Step Smoke Test

- Verify `||k_t||_2 == 1.0`, `alpha_t ∈ (0, 1)`, `beta_t ∈ (0, 1)`, and test chunked Triton kernel (`fla.ops.gated_delta_rule`) vs step-by-step recurrence on `S = 512` tokens (must agree within `<1e-3`).

## Tradeoffs, Failure Modes & Scale Behavior

- Slightly more FLOP-intensive per token than Mamba-2 during chunkwise training due to triangular WY matrix inversion inside each chunk, but decisively stronger on retrieval, state tracking, and reasoning—making it the dominant 2025–2026 linear-attention primitive for frontier hybrids.
