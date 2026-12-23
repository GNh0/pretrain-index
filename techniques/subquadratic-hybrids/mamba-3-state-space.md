---
id: mamba-3-state-space
name: "Mamba-3 (Trapezoidal Discretization, Complex States & MIMO SSM)"
hardware_backends: [cuda-ampere-ada]
category: subquadratic-hybrids
modalities:
  - text
  - audio
  - video
  - bio-scientific
era: 2026
summary: "Upgrades Mamba-2 along three inference-first axes: exponential-trapezoidal discretization (convex blend of adjacent inputs instead of first-order Euler), complex-valued state transitions via a RoPE-equivalent input-dependent rotation for stronger state tracking, and a Multi-Input Multi-Output (MIMO) SSM raising decode arithmetic intensity up to 4x at fixed state size."
optimizes:
  - sample-efficiency
  - systems-throughput
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - Mamba-3
  - MIMO SSM
  - Trapezoidal SSM
scale_regimes:
  - small-mid
  - large
scaling_verdict: untested-at-scale
trades_off:
  - stability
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
  evolved_from:
    - mamba-2-structured-state-space
observations:
  - source_label: "Mamba-3: Improved Sequence Modeling using State Space Principles (Lahoti et al., 2026)"
    date: "2026-03"
    scale:
      params_total: "Sub-1B to multi-B SSM comparisons (exact per-run budgets not itemized here)"
      precision: "bf16"
    outcome: positive
    metric: "perplexity_state_tracking_and_decode_efficiency"
    delta: "Outperformed Mamba-2 and gated linear attention baselines across language modeling, state tracking, and retrieval while improving decode arithmetic intensity up to 4x via MIMO at fixed recurrent state size and negligible latency overhead"
    notes: "Introduces exponential-trapezoidal discretization (reducing need for a separate conv1d stem), complex-valued rotary state evolution, and MIMO matrix-matrix updates."
    source_url: "https://arxiv.org/abs/2603.15569"
    locator: "Section 2-5, Table 1-4"
  - source_label: "Non-Commutative State Tracking with Input-Dependent Low-Rank Updates in Mamba-3 (Fujii & Yamakita, 2026)"
    date: "2026-12"
    scale:
      params_total: "Single-block state-tracking & shell-game evaluations"
      precision: "fp32/bf16"
    outcome: positive
    metric: "non_commutative_state_tracking"
    delta: "Extending Mamba-3's diagonal transition with an input-dependent rank-1 reflection enabled perfect final-position accuracy on cyclic and adjacent-transposition words and solved the fixed-timing five-cup shell game within a single chunkwise-parallel block"
    notes: "Retains Mamba-3's trapezoidal input injection, RoPE, readout, and chunkwise parallelization; ablations confirm input-dependent decay aids longest jittered sequences."
    source_url: "https://arxiv.org/abs/2609.28273"
    locator: "Abstract, v3 (submitted 2026-09-23, revised 2026-12-17)"
  - source_label: "Understanding Mamba-3 Through Oscillatory Dynamics (Liang & Song, 2026)"
    date: "2026-10"
    scale:
      params_total: "Controlled state-tracking & LM pretraining comparisons"
      precision: "bf16"
    outcome: positive
    metric: "state_tracking_and_long_context_generalization"
    delta: "Interpreting Mamba-3's input-dependent rotations as underdamped second-order oscillatory dynamics outperformed non-oscillatory damping on state tracking and improved long-context prediction and length generalization"
    notes: "Interventions in pretrained models establish the importance of learned phase in regulating how retained state combines with incoming updates."
    source_url: "https://arxiv.org/abs/2610.13341"
    locator: "Abstract, submitted 2026-10-09"
assumptions:
  relies_on:
    - "Custom SSD-v3 / Triton/CUDA kernels supporting complex (rotary) state pairs and MIMO rank-R matmuls"
    - "Balanced MIMO rank R vs state size N so decode remains compute-useful without inflating HBM state reads"
  why_it_stalled: "Published March 2026; ecosystem adoption inside production serving engines (vLLM/SGLang) and 100B+ frontier hybrid runs is still ramping up."
sources:
  - title: "Mamba-3: Improved Sequence Modeling using State Space Principles"
    url: "https://arxiv.org/abs/2603.15569"
    kind: paper
  - title: "Non-Commutative State Tracking with Input-Dependent Low-Rank Updates in Mamba-3"
    url: "https://arxiv.org/abs/2609.28273"
    kind: paper
  - title: "Understanding Mamba-3 Through Oscillatory Dynamics"
    url: "https://arxiv.org/abs/2610.13341"
    kind: paper
---

## Problem & Motivation

`mamba-2-structured-state-space` unlocked massive Tensor Core training speed via scalar-identity Structured State Space Duality (SSD), yet suffered from three fundamental bottlenecks:
1. **First-order Euler discretization:** Sampling only the right endpoint (`B_t x_t`) injects discretization error on fast-changing inputs, requiring a bolted-on `conv1d` stem to recover local context.
2. **Purely real scalar decay:** Real non-negative diagonal decay `a_t in (0, 1)` cannot represent *oscillatory rotations*, limiting `TC^0` state tracking (e.g., parity, modular counting).
3. **Memory-bound SISO decode:** Single-Input Single-Output updates perform tiny rank-1 outer products against a large state loaded from HBM—leaving GPU Tensor Cores largely idle during autoregressive decode.

**Mamba-3** addresses all three limitations simultaneously while preserving linear-time chunkwise SSD parallelism.

## Mechanism & Clean-Room Architecture

1. **Exponential-Trapezoidal Discretization:** Replaces Euler with a convex combination of adjacent endpoints `(t-1, t)` controlled by a data-dependent blend gate `lambda_t in (0, 1)`:
   `h_t = exp(dt_t * A_t) * h_{t-1} + (1 - lambda_t) * dt_t * exp(dt_t * A_t) * B_{t-1} x_{t-1} + lambda_t * dt_t * B_t x_t`
   Because it naturally mixes consecutive inputs inside the recurrence, it provides a smoother second-order-like filter (reducing reliance on a separate short causal `conv1d`).
2. **Complex-Valued / RoPE-Equivalent State Dynamics:** Parameterizes pairs of state coordinates as complex numbers with data-dependent phase rotation `theta_t`—implemented cleanly in **real arithmetic** as a 2×2 cumulative rotary transformation (`RoPE` with *data-dependent* angles `sum_{i<=t} theta_i` on `B_t` and `C_t`!).
3. **MIMO (Multi-Input Multi-Output) Formulation:** Replaces rank-1 `B_t x_t^T` updates with rank-`R` matrix updates `B_t X_t^T` (where `R`, e.g., `R = 4`, projects inputs/outputs into `R` coupled channels against the **same** fixed state size!), multiplying arithmetic intensity by up to `R`× during decode without enlarging the KV/SSM state buffer!

```python
import torch

def mamba3_step_ref(
    h: torch.Tensor,          # [B, H, D, N] (FP32 state, N even for rotary pairs)
    x: torch.Tensor,          # [B, H, D, R] (MIMO rank R; R=1 recovers SISO)
    B_mat: torch.Tensor,      # [B, H, N, R]
    C_mat: torch.Tensor,      # [B, H, N, R]
    prev_bx: torch.Tensor,    # [B, H, D, N] previous step's rotated B_{t-1} x_{t-1}^T
    decay: torch.Tensor,      # [B, H] in (0, 1), exp(dt * A)
    dt: torch.Tensor,         # [B, H] > 0
    lam: torch.Tensor,        # [B, H] trapezoidal blend in (0, 1)
    cos_t: torch.Tensor,      # [B, H, N//2] cumulative data-dependent rotary cos
    sin_t: torch.Tensor,      # [B, H, N//2] cumulative data-dependent rotary sin
):
    """Conceptual single-step Mamba-3 recurrence (trapezoidal + complex RoPE + MIMO).
    Production training uses the chunkwise SSD-v3 Triton/CUDA kernel.
    """
    def apply_pair_rot(t: torch.Tensor, c: torch.Tensor, s: torch.Tensor):
        t1, t2 = t[..., 0::2, :], t[..., 1::2, :]
        c_, s_ = c.unsqueeze(-1), s.unsqueeze(-1)
        out1 = t1 * c_ - t2 * s_
        out2 = t1 * s_ + t2 * c_
        return torch.stack([out1, out2], dim=-2).flatten(-3, -2)

    # Rotate B and C by cumulative data-dependent complex phase (equivalent to complex state A!)
    B_rot = apply_pair_rot(B_mat.float(), cos_t.float(), -sin_t.float())
    C_rot = apply_pair_rot(C_mat.float(), cos_t.float(), sin_t.float())

    # MIMO outer product: [B, H, D, N]
    cur_bx = torch.einsum("bhdr,bhnr->bhdn", x.float(), B_rot)
    a = decay.float().unsqueeze(-1).unsqueeze(-1)
    d = dt.float().unsqueeze(-1).unsqueeze(-1)
    l = lam.float().unsqueeze(-1).unsqueeze(-1)

    # Exponential-trapezoidal state update
    h_new = a * h + (1.0 - l) * d * a * prev_bx + l * d * cur_bx
    # MIMO readout collapsed over rank R: [B, H, D, R]
    y = torch.einsum("bhdn,bhnr->bhdr", h_new, C_rot)
    return y.to(x.dtype), h_new, cur_bx
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Cumulative phase precision (`cumsum(theta_t)`):** Data-dependent rotary angles drift over very long contexts (100K+) if accumulated in BF16. Always compute `cum_theta = cumsum(theta_t.float())` in FP32 (wrapping modulo `2 * pi` if needed) before `cos`/`sin`.
- **Sign conjugate convention (`B` vs `C`):** Applying `+theta` to `C` and `-theta` to `B` cancels the absolute phase cleanly for `j = i` and leaves `theta_{j+1} + ... + theta_i` between `j` and `i`. Flipping the sign on one breaks complex state associativity!
- **Trapezoidal carry buffer (`prev_bx`):** Unlike Mamba-2 (which only carries `h_{t-1}` plus a `conv1d` ring buffer), decode must carry `prev_bx` (or pre-rotated `B_{t-1}, x_{t-1}`) across step boundaries—remember to zero `prev_bx` at **document-start boundaries** during packed-sequence training!
- **MIMO rank `R` vs decode latency:** Increasing `R` improves decode FLOP utilization up to the ridge point of the GPU (typically `R = 2` to `4`). Beyond that, projection parameter growth eats into efficiency gains.
- **Hybrid attention still wins verbatim needle lookup:** Just like Mamba-2, Mamba-3 works best in hybrid SSM+Attention ratios for frontier-grade exact long-context copying.

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| MIMO rank `R` | `4` | `2` to `4` | `R = 1` reduces to SISO Mamba-2-like update |
| `lambda_t` (trapezoidal) | Sigmoid-gated `(0, 1)` | `(0, 1)` | `lambda = 1` recovers right-endpoint Euler |
| Complex pair layout | Interleaved `(2i, 2i+1)` | Even `N` required | Implemented as data-dependent RoPE on `B, C` |
| State & phase dtype | `fp32` | `fp32` | Mandatory for `cumsum(theta)` and long-range `h` |
| `BC` normalization | `QK-Norm` / RMSNorm on `B, C` | Recommended | Stabilizes MIMO outer-product norms |

## 100-Step Smoke Test

1. **Euler limit test:** Set `lam = 1.0`, `theta = 0.0`, `R = 1` and verify output matches standard Mamba-2 SSD recurrence within `< 1e-4`.
2. **Phase-rotation invariance test:** Add a constant phase offset `+phi` to the initial cumulative angle and verify `y_t` is invariant (confirms conjugate `-theta` / `+theta` signs match!).
3. **Document packing boundary check:** Zero `prev_bx` and `h` at doc boundaries and confirm doc 2 output is unaffected by doc 1 perturbations.

## When NOT to Use

- Deployments requiring immediate battle-tested vLLM/SGLang kernel support today (Mamba-2 or `gated-deltanet-linear-attention` currently enjoy wider serving integration).
- Short-context (`<= 4K`) models where pure dense FlashAttention-3/4 is simpler and hits peak Tensor Core MFU.
