---
id: mamba-2-structured-state-space
name: Mamba-2 (Structured State Space Duality / SSD)
hardware_backends: [hardware-agnostic, cuda-ampere-ada]
category: subquadratic-hybrids
modalities:
  - text
  - audio
  - bio-scientific
  - multimodal
era: 2024
summary: "Replaces quadratic attention with a hardware-friendly selective State Space Model using scalar-identity state transition A_t I, establishing exact duality with chunked masked linear attention so training runs via Tensor Core matmuls while inference stays O(1) memory per token."
optimizes:
  - systems-throughput
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Mamba-2
  - SSD
  - Structured State Space Duality
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - downstream-inference
blast_radius: distributed-kernel
symptoms_addressed:
  - oom-activation-memory
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - hybrid-ssm-transformer-interleaving
    - relu-squared-activation
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Transformers are SSMs: Mamba-2 (Dao & Gu, ICML 2024)"
    date: "2024-05"
    scale:
      params_total: "130M-2.7B"
      tokens: "300B"
      precision: "bf16"
    outcome: positive
    metric: "training_speed_and_perplexity"
    delta: "At N=64, the SSD implementation ran 2x-8x faster than Mamba-1's fused scan using tensor-core matrix multiplication. A separate benchmark found little SSD slowdown as N increased. On the Pile, ~125M-1.3B Mamba-2 language models matched or beat the Transformer++ baseline on perplexity."
    notes: "Pure SSMs still lag full softmax attention on exact associative recall / copy-heavy needle-in-a-haystack tasks, motivating hybrid SSM-Transformer architectures."
    source_url: "https://arxiv.org/abs/2405.21060"
    locator: "Section 4-7, Table 1-3; Section 9.2-9.3, Figure 9-10"
  - source_label: "Nemotron-H (NVIDIA, 2025)"
    date: "2025-04"
    scale:
      params_total: "8B & 56B hybrid Mamba-2"
      tokens: "15T-20T"
      precision: "fp8"
    outcome: positive
    metric: "production_scale_accuracy_and_throughput"
    delta: "Scaled Mamba-2 layers interleaved with ~8% full attention across 15T-20T tokens, matching or beating pure Transformer peers while delivering up to 3x faster long-context inference"
    source_url: "https://arxiv.org/abs/2504.03624"
    locator: "Section 2, Table 1-3"
sources:
  - title: "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality"
    url: "https://arxiv.org/abs/2405.21060"
    kind: paper
  - title: "Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models"
    url: "https://arxiv.org/abs/2504.03624"
    kind: report
---

## Mechanism

Mamba-1 used diagonal per-channel state transitions `A_t`, forcing slow associative-scan CUDA kernels that underutilized Tensor Cores. **Mamba-2 (SSD)** restricts `A_t` to a scalar-times-identity decay `a_t I` per head, revealing exact mathematical duality between selective SSMs and **semiseparable masked linear attention**:
- Split sequence `S` into chunks of length `Q` (e.g., `64` or `128`).
- Compute intra-chunk outputs via dense Tensor Core `matmul` (like local linear attention with decay mask `L`).
- Propagate compact `[H, d_head, d_state]` states sequentially across chunks via fast inter-chunk recurrence.
- **Parallel-block layout:** Mamba-2 projects `X, B, C, dt` in parallel from the block input (like QKV projections) and adds a pre-output GroupNorm/RMSNorm (`rmsnorm_gated`) for stability and easy Tensor Parallelism (`TP`).

## Minimal Clean-Room Pseudocode

```python
# Conceptual chunked SSD recurrence (use fla-org/flash-linear-attention or mamba_ssm fused Triton kernels in production)
import torch

def ssd_recurrent_step(state: torch.Tensor, x_t: torch.Tensor, B_t: torch.Tensor, C_t: torch.Tensor, a_t: torch.Tensor):
    # state: [B, H, P, N], x_t: [B, H, P], B_t/C_t: [B, H, N], a_t: [B, H] in (0, 1)
    state = state * a_t[..., None, None] + torch.einsum("bhp,bhn->bhpn", x_t, B_t)
    y_t = torch.einsum("bhpn,bhn->bhp", state, C_t)
    return y_t, state
```

## Hyperparameter Knobs & Safe Defaults

- **State dimension `d_state` (`N`):** `64` or `128` (larger `N` directly improves in-context recall capacity at minimal speed cost).
- **TP sharding (`group_norm` / `RMSNormGated`):** Place `RMSNorm` *before* the final output projection `W_out` so TP ranks normalize independently without cross-rank sync, and keep `A_log` and `dt_bias` in **FP32** with `weight_decay = 0.0`.

## 100-Step Smoke Test

- Verify exact equivalence (`max |diff| < 1e-3`) between the chunked training forward pass and step-by-step recurrent decode pass on a random sequence of length 512, and confirm `a_t = exp(dt * A)` stays strictly in `(0, 1)` (if `A` becomes positive, states explode to `Inf` instantly!).

## Tradeoffs, Failure Modes & Scale Behavior

- **Fundamental recall ceiling:** Fixed-size state `[H, P, N]` cannot store arbitrary verbatim lookup tables over 128K tokens; for frontier general-purpose LLMs, interleave with `~8%–25%` full attention layers (`hybrid-ssm-transformer-interleaving`) or upgrade the recurrence rule to `gated-deltanet-linear-attention`.
