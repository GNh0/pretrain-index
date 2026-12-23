---
id: galore-and-apollo-low-rank-optimizers
name: "Low-Rank Gradient Projection Optimizers (GaLore & APOLLO)"
category: optimizers
modalities:
  - modality-agnostic
era: 2024
summary: "Enables full-parameter LLM training (unlike frozen-base LoRA) with drastically reduced optimizer state memory: GaLore stores AdamW moments in periodically updated SVD gradient subspaces, while APOLLO replaces expensive SVD with pure random projections and structured scaling to approach SGD-like memory at AdamW quality."
optimizes:
  - systems-throughput
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - GaLore
  - APOLLO
  - APOLLO-Mini
  - Gradient Low-Rank Projection
secondary_categories:
  - memory-activation-kernels
scale_regimes:
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - sample-efficiency
step_overhead: high-unless-fused
blast_radius: optimizer-loop
symptoms_addressed:
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - quantized-optimizer-states-8bit
    - kahan-summation-bf16-training
  conflicts_with: []
  evolved_from:
    - adafactor-factored-moments
observations:
  - source_label: "GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection (Zhao et al., ICML 2024)"
    date: "2024-03"
    scale:
      params_total: "60M-7B Llama (pretraining 7B on single 24GB GPU with 8-bit/layerwise)"
      precision: "bf16"
    outcome: positive
    metric: "optimizer_memory_and_val_perplexity"
    delta: "Cut optimizer state memory by up to 65.5% (and up to 82.5% with 8-bit quantization) while matching full-rank AdamW pretraining perplexity closely across 60M-1B and 7B runs"
    notes: "Key difference vs LoRA: weights remain full-rank because the low-rank SVD subspace rotates every `T` steps."
    source_url: "https://arxiv.org/abs/2403.03507"
    locator: "Abstract, Section 3-4"
  - source_label: "APOLLO: SGD-like Memory, AdamW-level Performance (Zhu et al., 2024)"
    date: "2024-12"
    scale:
      params_total: "60M-7B Llama (7B on single GPU <12GB)"
      precision: "bf16"
    outcome: positive
    metric: "memory_throughput_and_val_perplexity"
    delta: "Eliminated GaLore's SVD overhead using pure random projection + channel/tensor-wise scaling; APOLLO-Mini (rank-1) hit SGD-level optimizer memory and up to 3x throughput via larger batch sizes"
    notes: "Structured scaling removes redundant element-wise adaptivity in AdamW while keeping updates full-rank."
    source_url: "https://arxiv.org/abs/2412.05270"
    locator: "Abstract, Section 3-4"
assumptions:
  relies_on:
    - "Training is severely **optimizer-HBM bound** (e.g., single-GPU / consumer VRAM pretraining or giant dense models where optimizer states limit batch size)."
    - "For GaLore: gradient matrix exhibits slow-changing dominant singular subspaces over intervals of `T = 200` steps."
  why_it_stalled: "On well-provisioned multi-node H100/B200 clusters with FSDP/ZeRO sharding, optimizer states occupy a modest fraction of total HBM; SVD wall-clock overhead (GaLore) and rank/scaling tuning often lose to standard sharded AdamW + FP8/8-bit states."
sources:
  - title: "GaLore: Memory-Efficient LLM Training by Gradient Low-Rank Projection"
    url: "https://arxiv.org/abs/2403.03507"
    kind: paper
  - title: "GaLore Official Repository"
    url: "https://github.com/jiaweizzhao/GaLore"
    kind: repository
  - title: "APOLLO: SGD-like Memory, AdamW-level Performance"
    url: "https://arxiv.org/abs/2412.05270"
    kind: paper
---

## Problem & Motivation

For a 7B parameter model in BF16, AdamW's FP32 master weights + first/second moments (`m, v`) consume ~`84 GB` before storing a single activation tensor. Parameter-efficient adapters like LoRA shrink memory by freezing the base weights, which restricts optimization to a low-rank manifold and hurts pretraining from scratch. **GaLore** and **APOLLO** preserve **full-parameter training** while storing AdamW's state strictly in a compact low-rank subspace (`r << min(m, n)`).

## Mechanism & Clean-Room Architecture

- **GaLore (SVD subspace projection of Adam moments):**
  1. Given gradient $G_t \in \mathbb{R}^{m \times n}$ ($m \le n$), every `T = 200` steps compute the left top-r singular vectors $P_t \in \mathbb{R}^{m \times r}$ via SVD.
  2. Project gradient into the low-rank subspace: $R_t = P_t^T G_t \in \mathbb{R}^{r \times n}$.
  3. Run standard AdamW exclusively on the tiny $[r, n]$ tensors (`m_r, v_r`), producing $\tilde{R}_t$.
  4. Project back to full shape and scale: $\Delta W_t = -\eta_t \cdot \alpha \cdot P_t \tilde{R}_t$.
  (Because $P_t$ rotates periodically, weights traverse the full rank of $\mathbb{R}^{m \times n}$.)

- **APOLLO (SVD-free random projection + structured scaling):**
  Observes that AdamW's update mainly acts as a structured learning-rate scaler (`channel-wise` or `tensor-wise`) rather than needing exact element-wise rotation. It projects $G_t$ via a cheap **random matrix** $P$ (refreshed every `T` steps, **zero SVD!**), runs low-rank Adam to get $\tilde{R}_t$, computes the ratio of norms between $\tilde{R}_t$ and $R_t$ per channel (or scalar tensor-wise in **APOLLO-Mini** at `r = 1`), and scales the **original full-rank gradient $G_t$** directly!

```python
import torch

@torch.no_grad()
def apollo_channelwise_update(
    G: torch.Tensor,               # [m, n] full gradient (assume m <= n)
    P: torch.Tensor,               # [r, m] random projection matrix (no SVD!)
    m_low: torch.Tensor,           # [r, n] low-rank Adam first moment
    v_low: torch.Tensor,           # [r, n] low-rank Adam second moment
    step: int,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    scale: float = 1.0,
) -> torch.Tensor:
    R = P @ G                      # [r, n]
    m_low.mul_(beta1).add_(R, alpha=1.0 - beta1)
    v_low.mul_(beta2).addcmul_(R, R, value=1.0 - beta2)
    bc1 = 1.0 - beta1 ** step
    bc2 = 1.0 - beta2 ** step
    R_tilde = (m_low / bc1) / ((v_low / bc2).sqrt() + eps)  # [r, n]

    # Channel-wise scaling ratio applied directly to FULL-RANK gradient G
    col_ratio = R_tilde.norm(dim=0, keepdim=True) / R.norm(dim=0, keepdim=True).clamp_min(1e-8)
    return scale * (G * col_ratio)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **GaLore SVD wall-clock trap:** Running FP32 `torch.linalg.svd` on every 2D matrix simultaneously every 200 steps causes visible periodic step stalls (and can crash on ill-conditioned BF16 matrices). Always cast to FP32 before SVD and stagger updates across layers or switch to **APOLLO** (zero SVD).
- **Scale factor `alpha` / `scale` matters hugely:** Because projecting back or scaling reduces update norms, GaLore uses `scale = 0.25` (with tuned LR) for pretraining; mismatching `scale` silently shifts effective LR by `4x`.
- **Keep embeddings, LM head, and 1D norms on standard AdamW:** Low-rank projection is strictly for hidden 2D attention/MLP linear matrices. Projecting token embeddings or RMSNorm vectors destroys rare-token convergence.
- **Distributed ZeRO/FSDP note:** On multi-node clusters where optimizer states are already sharded `1/N` across dozens of GPUs, `quantized-optimizer-states-8bit` or standard BF16/FP32 AdamW avoids all projection overhead and usually wins in wall-clock time-to-loss.

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `rank` (`r`) | `128 – 256` (GaLore/APOLLO), `1` (APOLLO-Mini) | `1 – 512` | Higher `r` closes the tiny gap to full AdamW at linear state-memory cost. |
| `update_proj_gap` (`T`) | `200` steps | `100 – 500` | Too small slows GaLore via SVD; too large leaves subspaces stale. |
| `scale` (`alpha`) | `0.25` (GaLore pretrain) / `1.0` (APOLLO) / `sqrt(128)` (APOLLO-Mini, `r=1`) | `0.1 – 1.0` (up to `sqrt(128)` for `r=1`) | Directly multiplies effective LR on projected matrices; APOLLO-Mini (`arXiv:2412.05270`) uses `scale = sqrt(128)` to compensate for rank-1 projection. |
| `proj_type` | `"std"` (smaller dim side) | `"std"`, `"right"`, `"left"` | Always project along the smaller matrix dimension to minimize memory. |

## 100-Step Smoke Test

1. Print peak CUDA memory allocated (`torch.cuda.max_memory_allocated()`) after step 5 vs standard AdamW: verify the expected `50%–85%` optimizer state reduction actually occurred (no accidental full-shape `m, v` buffers left on projected params).
2. Confirm `torch.isfinite(col_ratio).all()` (APOLLO) or SVD singular-vector finiteness (GaLore) across all projected layers.
3. Verify weight updates have full numerical rank across multiple projection updates (not trapped in a rank-`r` manifold).

## When NOT to Use

- Do **not** use GaLore or APOLLO on large multi-node GPU clusters where HBM is already comfortably above model+optimizer requirements — full AdamW or `muon-optimizer` / `dion-and-dion2-distributed-orthonormalized` converges cleaner with zero projection tuning.
- Avoid applying to embeddings, LM heads, or small 1D parameters.
