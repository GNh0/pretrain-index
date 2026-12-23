---
id: test-time-training-ttt
name: "Test-Time Training Layers (TTT-Linear, TTT-MLP & TTT-E2E)"
hardware_backends: [hardware-agnostic, tpu]
category: subquadratic-hybrids
modalities:
  - text
  - video
  - modality-agnostic
era: 2024
summary: "Frames the recurrent hidden state itself as a trainable model (linear matrix in TTT-Linear or 2-layer MLP in TTT-MLP) updated via inner-loop self-supervised gradient descent along the sequence, evolving in TTT-E2E (late 2025) to continual next-token-prediction updates inside sliding-window Transformers with meta-learned initialization."
optimizes:
  - downstream-inference
  - sample-efficiency
evidence_tier: T2_single_ablation
aliases:
  - TTT
  - TTT-Linear
  - TTT-MLP
  - TTT-E2E
  - Test-Time Training Layers
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: untested-at-scale
trades_off:
  - systems-throughput
  - stability
blast_radius: distributed-kernel
symptoms_addressed:
  - long-context-degradation
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - sliding-window-and-hybrid-local-global-attention
  conflicts_with: []
  evolved_from:
    - gated-linear-attention-gla
observations:
  - source_label: "Learning to (Learn at Test Time): RNNs with Expressive Hidden States (Sun et al., 2024)"
    date: "2024-07"
    scale:
      params_total: "125M-1.3B"
      seq_len: "Up to 32K"
      precision: "bf16"
    outcome: positive
    metric: "perplexity_and_long_context_scaling"
    delta: "TTT-Linear and TTT-MLP matched strong Transformer and Mamba baselines at matched scales and kept improving perplexity past 8K-32K context where Mamba plateaued"
    notes: "Uses mini-batch TTT with a dual-form matmul trick so inner-loop updates execute efficiently on GPUs/TPUs without serial token loops."
    source_url: "https://arxiv.org/abs/2407.04620"
    locator: "Section 2-4, Figure 1-6"
  - source_label: "End-to-End Test-Time Training for Long Context (TTT-E2E, 2025)"
    date: "2025-12"
    scale:
      params_total: "3B-class"
      seq_len: "Up to 128K"
      precision: "bf16"
    outcome: positive
    metric: "128k_loss_and_decode_latency"
    delta: "Applied continual test-time next-token-prediction updates directly inside a sliding-window Transformer with meta-learned initialization, matching full-attention scaling with constant-latency long-context inference (2.7x faster prefill/inference vs full attention at 128K)"
    source_url: "https://arxiv.org/abs/2512.23675"
    locator: "Section 2-4, Figure 1-5"
assumptions:
  relies_on:
    - "Mini-batch dual-form formulation (or fast JAX/Triton scan kernels) to amortize inner-loop updates across chunks"
    - "Careful meta-learning inner learning rate schedule and activation checkpointing across outer-loop second-order gradients"
  why_it_stalled: "TTT-Linear is closely related to un-gated DeltaNet; TTT-MLP and TTT-E2E require second-order gradients through inner SGD steps, creating high memory-I/O pressure, tricky meta-optimization instability, and immature serving support compared to Gated DeltaNet/KDA."
sources:
  - title: "Learning to (Learn at Test Time): RNNs with Expressive Hidden States"
    url: "https://arxiv.org/abs/2407.04620"
    kind: paper
  - title: "End-to-End Test-Time Training for Long Context (TTT-E2E)"
    url: "https://arxiv.org/abs/2512.23675"
    kind: paper
---

## Problem & Motivation

Every sequence model must compress past context `x_1, ..., x_{t-1}` into a state before predicting `x_t`. In linear RNNs/SSMs, that state is a fixed-capacity vector or matrix updated by a hand-designed linear rule; in full attention, the "state" is the entire uncompressed KV cache growing as `O(T)`.

**Test-Time Training (TTT)** observes that the hidden state of a sequence model can literally *be* a machine learning model `f(x; W_t)`, and the state update rule can literally *be* a gradient step of self-supervised learning on token `x_t`—turning long-context compression into online learning at test time. **TTT-E2E** (late 2025) lifts the inner objective from per-layer feature reconstruction up to the **end-to-end next-token cross-entropy loss** inside a sliding-window Transformer.

## Mechanism & Clean-Room Architecture

- **TTT-Linear / TTT-MLP (Sun et al., 2024):** Inside each layer, project tokens into *train view* `k_t = theta_K x_t`, *label view* `v_t = theta_V x_t`, and *test view* `q_t = theta_Q x_t`. The inner model `f(; W)` tries to predict `v_t` from `k_t` under loss `l(W; x_t) = ||f(k_t; W) - v_t||_2^2` (plus LayerNorm + residual: `f_norm(k) = k + LN(f_base(k))`), updating weights across mini-batches of size `b` (e.g., `b = 16`):
  `W_i = W_{i-1} - eta_i * grad_W l(W_{i-1}; batch_i)`
  Then output `z_t = f(q_t; W_i)`.
  Using the **dual form** for `TTT-Linear`, you avoid ever materializing the intermediate per-token matrices `W_t` inside a mini-batch—turning the inner SGD update into a fast causal matrix multiply `(Q K^T)`!
- **TTT-E2E (2025):** Replaces synthetic per-layer reconstruction with actual **next-token prediction CE** computed over chunks inside a sliding-window attention Transformer, updating a fast subset of MLP weights online at test time starting from a meta-learned initialization (trained via outer-loop meta-learning to be maximally plastic!).

```python
import torch
import torch.nn.functional as F

def ttt_linear_minibatch_dual_ref(
    q: torch.Tensor,      # [B, H, C, D] chunk queries (L2-normed or LN'd)
    k: torch.Tensor,      # [B, H, C, D] chunk keys
    v: torch.Tensor,      # [B, H, C, D] chunk values (target: v - k for residual f)
    W0: torch.Tensor,     # [B, H, D, D] state weight matrix at start of chunk
    eta: torch.Tensor,    # [B, H, C, 1] per-token inner learning rate
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dual-form mini-batch TTT-Linear step (without post-LN for clarity).
    Computes exact causal SGD outputs inside chunk C via matrix ops instead of serial loop!
    """
    # Residual prediction error against target v_target = v - k
    target = v.float() - k.float()                                # [B, H, C, D]
    pred_init = torch.matmul(k.float(), W0.float())               # [B, H, C, D]
    grad_b = pred_init - target                                   # dL / d(pred) [B, H, C, D]

    # Causal inner-product matrix: A[i, j] = eta_j * (q_i . k_j) for j <= i
    qk = torch.matmul(q.float(), k.float().transpose(-2, -1))     # [B, H, C, C]
    causal = torch.tril(torch.ones((q.shape[-2], k.shape[-2]), device=q.device, dtype=torch.bool))
    attn_dual = (qk * eta.float().transpose(-2, -1)).masked_fill(~causal, 0.0)

    # Dual readout: f(q; W_t) = q @ W0 - sum_{j<=t} eta_j * (q_t . k_j) * grad_b_j
    z = torch.matmul(q.float(), W0.float()) - torch.matmul(attn_dual, grad_b)
    # Chunk-end weight update carried to next chunk
    W_next = W0.float() - torch.matmul((k.float() * eta.float()).transpose(-2, -1), grad_b)
    return z.to(q.dtype), W_next
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Omit mini-batch dual form = 10× slowdown:** Running naive token-by-token SGD with `create_graph=True` explodes autograd memory and stalls GPUs completely. Always batch updates into chunks (`b = 16–64`) and use the dual form (or JAX `lax.scan` / custom Triton kernel).
- **Inner LR (`eta`) instability & catastrophic forgetting:** Setting `eta` too high causes early chunk gradients to wipe out global context memorized at the start of the document; TTT-Linear uses a **learnable per-token gated LR** `eta_t = base_eta * sigmoid(W_eta x_t) / b` (note the division by mini-batch size `b`!).
- **Mandatory LayerNorm inside `f` (and residual target `v - k`):** Without normalizing `f(k_t)` and predicting the residual delta `v_t - k_t`, `TTT-Linear` drifts aggressively on unscaled feature norms.
- **Outer-loop second-order memory blowup (especially TTT-E2E):** Differentiating through multiple inner next-token CE steps multiplies peak activation HBM drastically; use gradient checkpointing around every chunk boundary and carefully tune outer LR/clipping.
- **No standard forgetting gate in vanilla TTT-Linear:** Unlike `gated-deltanet-linear-attention`, vanilla TTT-Linear lacks an exponential decay factor `alpha_t`—making it slightly slower to flush obsolete document boundaries unless paired with doc resets or decay (cf. `titans-and-miras-neural-memory`).

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| Mini-batch size `b` | `16` (TTT-Linear/MLP) | `16` to `64` | Larger `b` boosts GPU utilization but increases update lag |
| `base_eta` | `~1.0` (divided by `b`) | `0.1` to `2.0` | Modulated per token by `sigmoid(W_eta x_t)` |
| Inner state model | `Linear` or `2-layer MLP` | Linear / MLP / Full blocks (E2E) | MLP stronger recall, slower backward |
| Outer-loop checkpointing | Per chunk | Mandatory for long `T` | Prevents OOM from second-order autograd graph |
| State precision | `fp32` | `fp32` | Prevents weight-update underflow in inner SGD |

## 100-Step Smoke Test

1. **Dual-vs-primal parity:** Verify `ttt_linear_minibatch_dual_ref` matches an explicit sequential inner-loop SGD (with frozen chunk start `W0`) within `< 1e-5` in FP32.
2. **Inner-LR gradient check:** Confirm `eta_gate` receives finite, non-zero outer gradients and stays smoothly inside `(0.05, 0.95) * base_eta / b`.
3. **Long-context adaptation check:** Feed a repeated synthetic block (`A, A`) and confirm loss on the second copy drops measurably even with global outer weights frozen (proving genuine test-time learning!).

## When NOT to Use

- Compute-constrained production pre-training where mature single-order kernels (`gated-deltanet-linear-attention`, `kimi-delta-attention-kda`, or `mamba-3-state-space`) offer far better MFU and serving support.
- Ultra-short sequences (`T <= 2K`) where inner-loop test-time adaptation barely fires.
