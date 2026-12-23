---
id: dion3-nordion2-full-stack-orthogonal
name: "Dion3 / NorDion2 (Full-Stack Orthogonal Updates & Gram Newton-Schulz)"
hardware_backends: [cuda-hopper-blackwell]
category: optimizers
modalities:
  - modality-agnostic
era: 2026
summary: "Full-stack revision of distributed Muon/NorMuon combining (1) stabilized float16 Gram Newton-Schulz with t=3 restart, (2) symmetric lower-triangular CuteDSL GEMM kernels on Hopper/Blackwell, (3) Dion2-style fractional top-L1 row orthogonalization with NorMuon per-neuron normalization and sqrt(1/f) LR transfer, and (4) shape-grouped megabatched FSDP2 communication — cutting Muon optimizer step time up to 6.5x while improving 1B–14B validation loss."
optimizes:
  - systems-throughput
  - compute-efficiency
  - stability
evidence_tier: T2_single_ablation
aliases:
  - Dion3
  - NorDion2
  - Gram Newton-Schulz
  - GNS
secondary_categories:
  - parallelism-communication
  - memory-activation-kernels
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
step_overhead: high-unless-fused
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - zero-fsdp-sharding
    - muon-rms-matching-and-split-qkv
    - mxfp8-microscaling-pretraining
    - flash-attention-4-blackwell
  conflicts_with: []
  evolved_from:
    - dion-and-dion2-distributed-orthonormalized
    - polar-express-and-normuon
observations:
  - source_label: "Dion3: Full-Stack Orthogonal Updates (Amsel, Zhang, Ahn, Naeimi, Feng, Chen, Dao & Langford, 2026)"
    date: "2026-08"
    scale:
      params_total: "1B dense Transformer (GQA + SWA)"
      tokens: "100B (ClimbMix)"
      precision: "MXFP8 weights + FP16 Gram Newton-Schulz"
    outcome: positive
    metric: "val_loss_and_lr_scaling_law"
    delta: "All Dion3 fractional settings (f=1/2, 1/8, 1/16) tracked ~0.01 CE below tuned NorMuon throughout training, with f=1/8 achieving the lowest final loss; optimal LR transferred cleanly via eta * sqrt(f) ≈ 0.01"
    notes: "Demonstrated that updating only a top-L1 fraction f of momentum rows with error feedback and NorMuon row-wise normalization not only cuts compute/communication by 1/f but slightly outperforms full-matrix NorMuon (f=1) once LR is scaled by 1/sqrt(f)."
    source_url: "https://arxiv.org/abs/2608.11612"
    locator: "Section 8.1, Fig. 3 & Fig. 4"
  - source_label: "Dion3 3B–14B Scaling Suite (Amsel et al., 2026)"
    date: "2026-08"
    scale:
      params_total: "3B, 4B, 7B, 14B dense Transformers"
      tokens: "10B (ClimbMix)"
      precision: "MXFP8 weights + FP16 Gram Newton-Schulz"
    outcome: positive
    metric: "val_loss_and_12_benchmark_downstream_accuracy"
    delta: "Dion3 (f=1/4, eta=0.02) beat NorMuon (eta=0.01) in val loss at every scale: 3B (-0.012, +1.0 pp), 4B (-0.011, -0.3 pp), 7B (-0.014, +0.1 pp), and 14B (-0.027 CE: 2.162 vs 2.189; +0.7 pp macro-avg: 58.1% vs 57.4%)"
    notes: "Downstream accuracy averaged across 12 standard tasks (ARC-E/C, BoolQ, COPA, HellaSwag, LAMBADA, MMLU, OpenBookQA, PIQA, RTE, TruthfulQA, WinoGrande)."
    source_url: "https://arxiv.org/abs/2608.11612"
    locator: "Section 8.1, Table 2 & Fig. 5"
  - source_label: "Dion3 Optimizer Step Runtime & Megabatching Benchmarks (Amsel et al., 2026)"
    date: "2026-08"
    scale:
      params_total: "1B–14B+ dense & MoE / Gemma (aspect ratio alpha=4 to 8)"
      hardware: "1x GH200 & 4x GH200 (FSDP2), Hopper & Blackwell CuteDSL kernels"
    outcome: positive
    metric: "optimizer_step_wall_clock_speedup"
    delta: "Gram NS + symmetric CuteDSL kernels gave 1.5x+ free-lunch speedup (2.0x on MoE/Gemma alpha=8); adding fractional updates yielded 3.6x (f=1/2) to 6.5x (f=1/4) total optimizer speedup; megabatching cut 1B/8-shard step time by 35% and 14B/32-shard (4-node) by 6%"
    notes: "Fractional row selection also reduces FSDP all-to-all optimizer communication volume proportionally by 1/f."
    source_url: "https://arxiv.org/abs/2608.11612"
    locator: "Section 7 (Table 1), Section 8.2 (Fig. 6), Appendix A (Figs. 9–10)"
assumptions:
  relies_on:
    - "Modern PyTorch >= 2.7 DTensor / FSDP2 (`fully_shard`) or DDP; note that `microsoft/dion`'s current `Dion3`/`NorDion2` FSDP2 path does not yet support simultaneous Tensor Parallelism (`FSDP2 + TP` remains legacy `Dion` only)."
    - "Gram Newton-Schulz requires float16 precision (not bfloat16) and a t=3 restart to suppress spurious negative Gram eigenvalues."
    - "Hidden 2D linear matrices use Dion3/NorDion2 while embeddings, LM head, biases, and 1D norms use a scalar optimizer (AdamW/Lion)."
  why_it_stalled: "Released August 2026; currently actively adopted in FSDP2/DDP stacks via `microsoft/dion` and `Dao-AILab/gram-newton-schulz`, while combined FSDP2+TP sharding support for Dion3/NorDion2 is still pending."
sources:
  - title: "Dion3: Full-Stack Orthogonal Updates"
    url: "https://arxiv.org/abs/2608.11612"
    kind: paper
  - title: "microsoft/dion Official Repository (Dion3 / NorDion2)"
    url: "https://github.com/microsoft/dion"
    kind: repository
  - title: "Dao-AILab/gram-newton-schulz (CuteDSL Symmetric GEMM & Gram NS Kernels)"
    url: "https://github.com/Dao-AILab/gram-newton-schulz"
    kind: repository
---

## Problem & Motivation

Standard `muon-optimizer` and `polar-express-and-normuon` require cubic-time (`O(n² m)`) dense Newton-Schulz iterations over full 2D parameter matrices at every step — consuming anywhere from `1%` to `17%` of total training wall time depending on architecture, aspect ratio, and FSDP shard communication. Earlier `dion-and-dion2-distributed-orthonormalized` addressed the algorithmic side (low-rank power iteration in Dion; fractional row selection in the Dion2 preprint, `arXiv:2512.16928`), but still left major FLOP, kernel-symmetry, numerical-precision, and distributed all-to-all overheads on the table.

**Dion3** — implemented and aliased in `microsoft/dion` as **`NorDion2`** (`Dion3 is NorDion2`, `algorithm="nordion2"`) — attacks Muon's overhead across **all four layers of the stack**: algorithm, precision/numerics, GPU kernels, and distributed communication.

## Mechanism & Four Full-Stack Innovations

### 1. Stabilized Gram Newton-Schulz (`Dao-AILab/gram-newton-schulz`)
For $X \in \mathbb{R}^{n \times m}$ with $n \le m$, $\mathrm{polar}(X) = (X X^\top)^{-1/2} X$. Any odd Newton-Schulz polynomial $p_t(x) = x\,h_t(x^2)$ (e.g. Polar Express degree-5 polynomials) can be evaluated entirely on the **small symmetric $n \times n$ Gram matrix** $R_0 = X X^\top$ via:

$$
z_t = h_t(R_{t-1}), \qquad R_t = R_{t-1} z_t^2, \qquad Q_t = Q_{t-1} z_t, \qquad X_T = Q_T X
$$

This requires only **two rectangular GEMMs** ($X X^\top$ at the start and $Q_T X$ at the end) instead of rectangular multiplies at every step.

- **Critical stability fix (`t = 3` restart + `float16`):** Naive 5-step Gram NS diverges because low-precision rounding in $X X^\top$ introduces **spurious negative eigenvalues** ($\approx -4 \times 10^{-4}$), which blow up under inverse square-root polynomials. Dion3 eliminates this completely by:
  1. Casting normalized $X$ to **`float16`** (higher mantissa precision than `bfloat16`), and
  2. **Restarting at iteration `t = 3`**: materialize $X_2 = Q_2 X$, recompute fresh positive-semidefinite $R_2 = X_2 X_2^\top$, reset $Q_2 = I$, and run the final 3 steps.

### 2. Symmetric GEMM Kernels in CuteDSL (Hopper & Blackwell)
Because $R_t$, $Z_t$, and $Q_t$ are symmetric $n \times n$ matrices, Dion3 ships custom **CuteDSL** kernels (`nvidia-cutlass-dsl==4.5.2`) for $A B$ and $\alpha A B + \beta C$ that compute only the **lower triangle** and mirror to the upper triangle, cutting symmetric GEMM FLOPs roughly in half. Combined with Gram NS, this yields a **1.5×+ free-lunch speedup** on dense Transformers and **2.0× on high-aspect-ratio ($\alpha=8$) MoEs and Gemma** with zero trajectory change.

### 3. Fractional Top-ℓ₁ Selection + NorMuon Per-Neuron Normalization + Error Feedback
Formally superseding the Dion2 preprint (`arXiv:2512.16928`), the Dion3 (`NorDion2`) update rule selects only a fraction $f \in (0, 1]$ (recommended `f = 1/4` or `1/8`) of rows/columns of the momentum buffer $M$ (aligned to the FSDP-sharded dimension) by largest $\ell_1$ norm, runs Gram NS only on the $k \times m$ submatrix, applies **NorMuon's row-wise 2nd-moment normalization** with Frobenius-norm preservation, updates only those selected rows of $W$, and decays only those selected rows of $M$ by $\mu$ (preserving unselected gradients via error feedback).

### 4. Shape-Grouped Megabatched FSDP2 Communication
Rather than running all-to-all collectives on mini-batches of size `shard_count`, Dion3 packs all same-shape matrices across layers into a **single megabatch** per all-to-all collective, amortizing launch latency and improving NIC utilization (`-35%` optimizer step time on 1B/8-shard FSDP2).

```python
import math
import torch

def stabilized_gram_ns_fp16(X: torch.Tensor, coeffs: list[tuple[float, float, float]], eps: float = 1e-7):
    """Clean-room sketch of Algorithm 3 (Stabilized Gram Newton-Schulz, arXiv:2608.11612)."""
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = (X / (X.norm() + eps)).to(torch.float16)  # float16 avoids BF16 Gram eigenvalue drift
    n = X.shape[0]
    I = torch.eye(n, device=X.device, dtype=torch.float16)
    R = X @ X.T                                   # symmetric n x n Gram matrix
    Q = I.clone()

    for t, (a, b, c) in enumerate(coeffs, start=1):
        if t == 3:                                # restart at t=3 to reset spurious neg eigenvalues
            X = Q @ X
            R = X @ X.T
            Q = I.clone()
        Z = a * I + b * R + c * (R @ R)           # symmetric n x n polynomial step
        Q = Q @ Z
        R = R @ (Z @ Z)
    out = Q @ X
    return out.T if transposed else out

def dion3_nordion2_step(W, G, M, v_row, coeffs, lr=0.02, f=0.25, mu=0.9, beta2=0.95, wd=0.01, eps=1e-8):
    """Clean-room sketch of Algorithm 4 (Dion3 / NorDion2 single-matrix update)."""
    M.add_(G)
    k = max(1, math.ceil(M.shape[0] * f))
    idx = torch.topk(M.abs().sum(dim=1), k=k, largest=True).indices
    O = stabilized_gram_ns_fp16(M[idx], coeffs).to(M.dtype)      # [k, m] orthogonal submatrix

    # NorMuon per-neuron (row-wise) adaptive normalization in FP32 with Frobenius norm preservation
    O_f = O.float()
    row_mean_sq = (O_f * O_f).mean(dim=1)
    v_row[idx] = beta2 * v_row[idx] + (1.0 - beta2) * row_mean_sq
    O_hat = O_f * torch.rsqrt(v_row[idx].unsqueeze(1) + eps)
    O_hat = (O_hat * (O_f.norm() / (O_hat.norm() + eps))).to(W.dtype)

    if wd > 0:
        W.mul_(1.0 - lr * wd)  # Applied to all rows of W (Alg. 4, arXiv:2608.11612)
    W[idx] = W[idx] - lr * O_hat
    M[idx] = M[idx] * mu                                          # error feedback on selected rows only
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Exact LR transfer law ($\eta \propto 1/\sqrt{f}$):** Because updating fraction $f$ scales the Frobenius update norm by $\sqrt{f}$, **you MUST scale learning rate up by $1/\sqrt{f}$** when shrinking $f$ (e.g., if tuned NorMuon uses $\eta=0.01$ at $f=1$, set $\eta=0.02$ at $f=1/4$ and $\eta \approx 0.028$ at $f=1/8$). Leaving $\eta$ unscaled will artificially under-step and look worse than NorMuon!
- **`Dion3` vs `NorDion2` checkpoint naming:** In `microsoft/dion`, `Dion3` is a direct alias (`Dion3 is NorDion2`, living in `dion/nordion2.py`), and `state_dict()["param_groups"]` stores **`algorithm="nordion2"`** under both names so checkpoints remain interchangeable.
- **Do NOT use `bfloat16` inside Gram Newton-Schulz:** While standard Muon runs NS in `bfloat16`, Gram NS in `bfloat16` suffers severe rounding errors that create negative eigenvalues in $X X^\top$. Stick to `float16` (and keep the `t = 3` restart).
- **FSDP2 + TP limitation:** As of `microsoft/dion`, `Dion3`/`NorDion2`, `Dion2`, `Muon`, and `NorMuon` support single GPU, DDP, and **FSDP2** (`fully_shard`), whereas **simultaneous FSDP2 + TP** is currently implemented only in legacy `Dion` (`dion.py`).
- **CUTLASS DSL version pin:** Installing `dion[gram-newton-schulz]` pins `nvidia-cutlass-dsl==4.5.2`, which aligns with current FlashAttention-4 / Blackwell stacks (resolving earlier `4.4.2` conflicts).

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `fraction` (`f`) | `0.25` (or `0.125`) | `0.125 – 0.50` | Subselect along the FSDP-sharded dimension; cuts NS compute & all-to-all comm by $1/f$. |
| `lr` ($\eta$) | $\eta_{\text{NorMuon}} / \sqrt{f}$ | `0.015 – 0.03` (at `f=0.25`) | Follow $\eta\sqrt{f} = \text{const}$ transfer law from tuned `f=1` NorMuon baseline. |
| `mu` (momentum / EF) | `0.90` | `0.90 – 0.95` | Transfers directly from tuned NorMuon without retuning (Section 8.1). |
| `muon_beta2` | `0.95` | `0.90 – 0.98` | EMA decay for per-neuron row second moment `v_row` (NorMuon component). |
| `use_gram_newton_schulz` | `True` (Hopper/Blackwell) | `True` / `False` | Enables FP16 restarted Gram NS + CuteDSL symmetric GEMM kernels. |

## 100-Step Smoke Test

1. Set `fraction = 1.0` and verify 100-step loss closely tracks baseline `NorMuon` (checking that FP16 Gram NS with `t=3` restart introduces no divergence or NaN).
2. Drop to `fraction = 0.25` and multiply `lr` by `2.0` ($\eta / \sqrt{0.25}$); verify validation loss matches or beats `fraction = 1.0` while CUDA-event optimizer step time drops by `3×–6×`.
3. Verify checkpoint save/reload preserves `M`, `v_row`, and `algorithm="nordion2"` cleanly without a post-resume loss spike.

## When NOT to Use

- If your training stack requires **simultaneous FSDP2 + Tensor Parallelism** today without custom sharding adapters (until `microsoft/dion` adds TP support to `nordion2.py`, use legacy `Dion` or ZeRO-1 distributed Muon).
- On older pre-Hopper GPUs (`A100`/`V100`) where CuteDSL Hopper/Blackwell symmetric GEMM kernels are unavailable (you can still run the `NorDion2` fractional update + PyTorch Gram NS, though without the full CuteDSL kernel speedup).
