---
id: polar-express-and-normuon
name: Polar Express Orthogonalization & NorMuon Variance Normalization
hardware_backends: [hardware-agnostic, apple-mlx]
category: optimizers
modalities:
  - text
  - vision
era: 2025
summary: "Upgrades Muon along two orthogonal axes: Polar Express replaces fixed quintic Newton-Schulz coefficients with minimax-optimal per-iteration polynomials for faster BF16 polar convergence, while NorMuon adds low-memory neuron-wise (row/col) second-moment normalization."
optimizes:
  - compute-efficiency
  - sample-efficiency
  - stability
evidence_tier: T2_single_ablation
aliases:
  - Polar Express
  - NorMuon
  - Adaptive Muon
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: scales-up
trades_off: []
step_overhead: high-unless-fused
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - cautious-weight-decay
    - qk-norm
  conflicts_with: []
  evolved_from:
    - muon-optimizer
    - adafactor-factored-moments
observations:
  - source_label: "The Polar Express (Amsel et al.)"
    date: "2025-05"
    scale:
      params_total: "124M-1.5B GPT models"
      precision: "bf16"
    outcome: positive
    metric: "val_loss_and_polar_error"
    delta: "Achieved lower worst-case singular value error in 5 BF16 steps than fixed Newton-Schulz, translating to lower validation loss across GPT pre-training runs"
    notes: "Uses iteration-specific Remez/minimax polynomial coefficients with a safety cushion for BF16 rounding stability."
    source_url: "https://arxiv.org/abs/2505.16932"
    locator: "Section 3-5, Table 1-2"
  - source_label: "NorMuon: Making Muon More Efficient and Scalable (Li et al.)"
    date: "2025-10"
    scale:
      params_total: "124M-1.1B LLMs"
      precision: "bf16"
    outcome: positive
    metric: "sample_efficiency_and_memory"
    delta: "Outperformed both AdamW and vanilla Muon in training efficiency while keeping optimizer state memory far below AdamW via row/neuron-wise second moments"
    notes: "Addresses Muon's lack of per-neuron adaptive step scaling by tracking a single variance scalar per output neuron (similar in memory footprint to Adafactor's factored second moment)."
    source_url: "https://arxiv.org/abs/2510.05491"
    locator: "Section 3-4, Table 1"
  - source_label: "modded-nanogpt speedrun"
    date: "2025-11"
    scale:
      params_total: "124M"
      tokens: "<350M"
      precision: "bf16"
    outcome: positive
    metric: "wall_clock_to_3.28_val_loss"
    delta: "Both Polar Express and NorMuon were adopted directly into record-breaking <40s 8xH100 speedrun recipes"
    notes: "Demonstrated wall-clock wins even under strict 8xH100 runtime pressure."
    source_url: "https://github.com/KellerJordan/modded-nanogpt"
    locator: "README techniques list"
  - source_label: "TinyStories on an M1 Pro (VincentLi1, MLX 0.33.0)"
    date: "2026-12"
    scale:
      params_total: "9.7M (9,703,680)"
      tokens: "19,734,528 vs 19,273,728"
      seq_len: 512
      precision: "BF16 compute, FP32 master weights"
      hardware: "Apple M1 Pro, 14-core GPU, 16 GB"
    outcome: neutral
    metric: "tinystories_val_loss_900s"
    delta: "Adding NorMuon row scaling to Muon: 1.614503 to 1.612072 (-0.002431 nats/token), throughput 21,924 to 21,413 tokens/s."
    notes: "TinyStories V2 selection cross-entropy after 900 active training seconds. One tuning seed (191), 6,144 tokens/step, 131,072 validation tokens. Row second-moment decay 0.95, preserving projection update norms. Same Newton-Schulz coefficients, no Polar Express. Small difference with uncertain repeatability."
    source_url: "https://github.com/VincentLi1/tinystories-pretrain-index/blob/d5593168bdfc11ca41a7c50c83205edd7748bb64/RESULTS.md"
    locator: "Index-assisted trials, index.r3 vs index.r4 (linked result.json files)"
sources:
  - title: "The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm"
    url: "https://arxiv.org/abs/2505.16932"
    kind: paper
  - title: "NorMuon: Making Muon more efficient and scalable"
    url: "https://arxiv.org/abs/2510.05491"
    kind: paper
  - title: "modded-nanogpt"
    url: "https://github.com/KellerJordan/modded-nanogpt"
    kind: repository
---

## Mechanism

Vanilla `muon-optimizer` has two mathematical limitations:
1. **Suboptimal fixed polynomial:** Repeating the same `(a, b, c)` quintic Newton-Schulz coefficients for 5 steps converges slowly on small singular values and can oscillate near `1.0` in BF16. **Polar Express** computes iteration-dependent minimax optimal odd polynomials `(a_k, b_k, c_k)` (with a BF16 safety factor `~1.01` to absorb rounding) that map the entire spectrum `[l, 1]` tightly onto `1` in 5 steps.
2. **No per-neuron adaptive scaling:** Orthogonalization equalizes *singular values*, not individual *output neuron* update norms (some FFN/attention rows still fire far more frequently than others). **NorMuon** applies a lightweight **row-wise EMA second moment** `v_row` to the orthogonalized update `O`, normalizing each neuron's RMS while preserving global update norm—capturing Adam's per-neuron adaptivity at `O(m)` memory instead of `O(m * n)`.

## Minimal Clean-Room Pseudocode

```python
import torch

# Iteration-specific Polar Express skeleton (replace coeffs with published Remez table for exact l_min)
def polar_express_step(G: torch.Tensor, coeffs: list[tuple[float, float, float]], eps: float = 1e-7) -> torch.Tensor:
    X = G.bfloat16()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() * 1.02 + eps)  # Safety factor prevents BF16 overshoot above 1.0
    for a, b, c in coeffs:
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.T if transposed else X

def normuon_row_normalize(O: torch.Tensor, v_row: torch.Tensor, beta2: float = 0.95, eps: float = 1e-8):
    # O: [out_dim, in_dim] orthogonalized update; v_row: [out_dim, 1]
    row_mean_sq = O.float().pow(2).mean(dim=-1, keepdim=True)
    v_row.mul_(beta2).add_(row_mean_sq, alpha=1.0 - beta2)
    O_normed = O.float() * torch.rsqrt(v_row + eps)
    # Rescale to preserve global Frobenius norm of O
    scale = O.float().norm() / (O_normed.norm() + eps)
    return (O_normed * scale).to(O.dtype)
```

## Hyperparameter Knobs & Safe Defaults

- **Polar Express safety factor**: Dividing initial `X` by `1.01–1.02 * norm` is essential in BF16 so singular values never exceed the polynomial's stability interval `[0, 1]`.
- **NorMuon `beta2`**: `0.95` for the row-wise second-moment buffer `v_row` (keep `v_row` in FP32).

## 100-Step Smoke Test

- Check singular value spread `sigma_max(O) / sigma_min(O)` on a random ill-conditioned `[512, 512]` test matrix in BF16: Polar Express should tighten the spectrum substantially faster than vanilla Newton-Schulz with zero `NaN`/`Inf` outputs.

## Tradeoffs, Failure Modes & Scale Behavior

- Polar Express is a near-free drop-in replacement for vanilla Muon's Newton-Schulz loop (same 5 matmuls, just different constants per iteration).
- NorMuon's row-wise `v_row` buffer adds `< 0.5%` optimizer memory vs full AdamW, though on `100B+` multi-trillion MoE runs public ablations are still catching up to Moonlight/Kimi K2's vanilla Muon baselines.
