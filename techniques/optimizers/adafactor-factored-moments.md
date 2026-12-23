---
id: adafactor-factored-moments
name: Adafactor (Row/Column Factored Second-Moment Optimizer)
hardware_backends: [hardware-agnostic, tpu]
category: optimizers
modalities:
  - modality-agnostic
era: 2018
summary: "Approximates Adam's O(m*n) second-moment matrix V_t as the outer product of row and column variance vectors R_t (m) and C_t (n), cutting optimizer memory to sublinear O(m+n) and pioneering factored second-moment ideas later revived in NorMuon."
optimizes:
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - Adafactor
  - Factored Second Moment
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: regime-dependent
trades_off:
  - stability
step_overhead: moderate
blast_radius: optimizer-loop
symptoms_addressed:
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - pre-ln-rmsnorm
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Adafactor: Adaptive Learning Rates with Sublinear Memory Cost (Shazeer & Stern, ICML 2018)"
    date: "2018-04"
    scale:
      params_total: "Transformer / T5 / PaLM (up to 540B)"
      precision: "bf16"
    outcome: positive
    metric: "optimizer_memory_and_convergence"
    delta: "Matched Adam perplexity on machine translation and scaled cleanly to T5-11B and PaLM-540B while cutting optimizer state memory by >80% via rank-1 row/col second-moment factorization + update clipping"
    notes: "Adafactor's row/col variance factorization directly inspired modern low-memory adaptive optimizers including NorMuon."
    source_url: "https://arxiv.org/abs/1804.04235"
    locator: "Section 3-6, Table 1-2"
sources:
  - title: "Adafactor: Adaptive Learning Rates with Sublinear Memory Cost"
    url: "https://arxiv.org/abs/1804.04235"
    kind: paper
  - title: "PaLM: Scaling Language Modeling with Pathways"
    url: "https://arxiv.org/abs/2204.02311"
    kind: report
---

## Mechanism

For a 2D weight matrix `W ∈ R^{m × n}`, Adam stores `m × n` floats for `v_t`. **Adafactor** minimizes I-divergence to find the best rank-1 approximation of `G^2` using only one row vector `R ∈ R^m` and one column vector `C ∈ R^n`:

```
R_t = beta2_t * R_{t-1} + (1 - beta2_t) * mean_col(G^2 + eps1)
C_t = beta2_t * C_{t-1} + (1 - beta2_t) * mean_row(G^2 + eps1)
V_hat_t = (R_t @ C_t^T) / mean(R_t)
```

To survive dropping first-moment momentum (or using low-bit momentum), Adafactor adds **update RMS clipping** (`U <- U / max(1, RMS(U) / d)` with `d = 1.0`) and a **growing `beta2_t = 1 - t^(-0.8)`** schedule!

## Minimal Clean-Room Pseudocode

```python
import torch

def adafactor_factored_rms(
    G: torch.Tensor,
    R: torch.Tensor,
    C: torch.Tensor,
    step: int,
    beta2: float | None = None,
    eps1: float = 1e-30,
):
    # G: [m, n], R: [m], C: [n] in FP32
    # Default growing schedule from Shazeer & Stern (2018) Alg. 4: beta2_t = 1 - t^(-0.8)
    beta2_t = (1.0 - max(step, 1) ** -0.8) if beta2 is None else beta2
    G_sq = G.float().pow(2) + eps1
    R.mul_(beta2_t).add_(G_sq.mean(dim=1), alpha=1.0 - beta2_t)
    C.mul_(beta2_t).add_(G_sq.mean(dim=0), alpha=1.0 - beta2_t)
    v_hat = torch.outer(R, C) / R.mean().clamp(min=eps1)
    u = G.float() * torch.rsqrt(v_hat)
    # RMS update clipping prevents sudden spikes when beta1 = 0
    rms_u = u.pow(2).mean().sqrt()
    return u / rms_u.clamp(min=1.0)
```

## Hyperparameter Knobs & Safe Defaults

- **Keep momentum `beta1 = 0.9` in BF16 (PaLM recipe):** Original Adafactor dropped momentum (`beta1 = 0`) which caused late-stage instability on some LLMs; PaLM kept a BF16 first-moment buffer (`2 bytes/param`) plus factored FP32 `R, C` for far better stability.
- **Relative step size caution:** Disable Adafactor's automatic `relative_step=True` heuristic (`lr ∝ RMS(W) / sqrt(t)`) when comparing against standard Cosine/`wsd-schedule` LLM recipes—explicit LR schedules are much more predictable.

## 100-Step Smoke Test

- Verify `R` and `C` remain strictly positive finite FP32 vectors and monitor `rms_u`: if update clipping triggers on `>50%` of steps, either `eps1` is too small or LR/init is mis-scaled.

## Tradeoffs, Failure Modes & Scale Behavior

- Largely superseded on GPU clusters by FSDP/ZeRO-sharded `adamw-decoupled` and `polar-express-and-normuon` (`NorMuon` revives Adafactor's exact row-wise second-moment factorization directly on top of Muon!). Still valuable on TPU/memory-starved setups where optimizer HBM is tight.
