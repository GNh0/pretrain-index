---
id: dion-and-dion2-distributed-orthonormalized
name: "Dion & Dion2 (Sharding-Friendly Distributed Orthonormalized Updates)"
hardware_backends: [cuda-ampere-ada]
category: optimizers
modalities:
  - modality-agnostic
era: 2025
summary: "Eliminates Muon's distributed FSDP/TP bottleneck (full-matrix unsharding for dense Newton-Schulz iterations): Dion uses amortized power iteration with low-rank error feedback across sharded matrices, while Dion2 orthonormalizes only a selected 25%-50% fraction of rows or columns per step."
optimizes:
  - systems-throughput
  - compute-efficiency
  - stability
evidence_tier: T2_single_ablation
aliases:
  - Dion
  - Dion2
  - Distributed Orthonormalized Updates
secondary_categories:
  - parallelism-communication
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
    - tensor-sequence-parallelism
    - muon-rms-matching-and-split-qkv
  conflicts_with: []
  evolved_from:
    - muon-optimizer
observations:
  - source_label: "Dion: Distributed Orthonormalized Updates (Ahn et al., Microsoft Research, 2025)"
    date: "2025-04"
    scale:
      params_total: "up to 3B LLM"
      precision: "bf16"
    outcome: positive
    metric: "wall_clock_throughput_and_val_loss"
    delta: "Matched or outperformed Muon and AdamW with substantial distributed compute/comm savings by replacing dense unsharded Newton-Schulz with amortized low-rank power iteration and error feedback"
    notes: "Designed natively for DDP, FSDP, and Tensor Parallelism without gathering full 2D matrices onto a single GPU."
    source_url: "https://arxiv.org/abs/2504.05295"
    locator: "Abstract, Section 2-4"
  - source_label: "Dion2: A Simple Method to Shrink Matrix in Muon (Ahn, Amsel & Langford, Microsoft/NYU, 2025)"
    date: "2025-12"
    scale:
      params_total: "300M & 1B"
      precision: "bf16"
    outcome: positive
    metric: "optimizer_step_speed_and_val_loss"
    delta: "Selecting only a fraction (e.g., 25%-50%) of rows/columns via L1-norm or uniform sampling before Newton-Schulz significantly sped up per-step compute while matching full Muon convergence"
    notes: "Far simpler implementation than Dion's power-iteration machinery while keeping FSDP/TP communication minimal."
    source_url: "https://arxiv.org/abs/2512.16928"
    locator: "Abstract, Section 2-4"
assumptions:
  relies_on:
    - "Hidden 2D linear layers are optimized with Dion/Dion2 while embeddings, LM head, norms, and 1D parameters remain on AdamW/Lion."
    - "Distributed error-feedback buffer is persisted cleanly inside checkpoints for exact resumption."
  why_it_stalled: "Dion's power-iteration path remains the only variant in `microsoft/dion` supporting simultaneous FSDP2+TP, while the Dion2 preprint (`arXiv:2512.16928`) was formally superseded in August 2026 by `dion3-nordion2-full-stack-orthogonal` (`arXiv:2608.11612`), which adds NorMuon row normalization, FP16 restarted Gram Newton-Schulz, CuteDSL symmetric kernels, and megabatching."
sources:
  - title: "Dion: Distributed Orthonormalized Updates"
    url: "https://arxiv.org/abs/2504.05295"
    kind: paper
  - title: "Dion2: A Simple Method to Shrink Matrix in Muon"
    url: "https://arxiv.org/abs/2512.16928"
    kind: paper
  - title: "microsoft/dion Official Repository"
    url: "https://github.com/microsoft/dion"
    kind: repository
---

## Problem & Motivation

Matrix-orthonormalizing optimizers like `muon-optimizer` replace noisy gradient singular spectra with uniform-magnitude orthogonal directions (`U V^T`), speeding up training and stabilizing learning-rate transfer across widths. However, standard Muon computes **5 dense Newton-Schulz iterations over every full 2D matrix**. Under FSDP/ZeRO-3 and Tensor Parallelism, each GPU only owns a shard of a matrix — forcing either redundant all-gathers (killing communication bandwidth) or expensive replicated matrix multiplications. **Dion** and **Dion2** bring Muon's spectral benefit natively to sharded distributed training.

## Mechanism & Clean-Room Architecture

- **Dion (low-rank amortized power iteration + error feedback):**
  1. Maintain momentum buffer $M_t \in \mathbb{R}^{m \times n}$ (which also acts as an error-feedback residual!).
  2. Perform a single step of **amortized block power iteration** of rank $r \ll \min(m, n)$ (e.g. `r = round(0.25 * min(m, n))`):
     - Project $B_t = M_t^T Q_{t-1}$ (sharded cleanly across GPUs via tiny rank $r$ `all_reduce`s!).
     - Orthonormalize small matrix $P_t = \text{orth}(M_t B_t)$ (via Cholesky-QR / QR) and normalize $R_t$.
  3. Apply the rank $r$ orthonormalized update $P_t R_t^T$ (scaled for shape matching) and **subtract the applied approximation from momentum** (`error feedback`: $M_t \leftarrow M_t - (1 - \mu) P_t R_t^T$) so unselected spectral directions accumulate and get applied on subsequent steps!

- **Dion2 (sparse row/column shrinking):**
  Dramatically simplifies Dion: at each step, select only a fraction $\alpha$ (e.g. `0.25`–`0.50`) of rows or columns of the momentum buffer (by largest $\ell_1$ norm or random sampling), run standard Muon Newton-Schulz **only on that shrunken submatrix**, apply the update strictly to the selected indices, and leave unselected indices in the momentum buffer with error feedback so nothing is ever lost.

```python
import torch

def dion2_submatrix_update(
    M: torch.Tensor,               # [m, n] momentum buffer (error-feedback residual)
    grad: torch.Tensor,            # [m, n] current gradient
    newton_schulz_fn,              # returns approximate polar factor of [k, n]
    mu: float = 0.95,
    select_frac: float = 0.25,     # orthonormalize top 25% rows by L1 norm
    select_mode: str = "l1",       # "l1" | "random"
):
    """Minimal single-GPU sketch of Dion2 row-selection + error-feedback update."""
    M.add_(grad)                   # accumulate new gradient into residual momentum
    m, n = M.shape
    k = max(1, int(round(m * select_frac)))

    if select_mode == "l1":
        scores = M.abs().sum(dim=1)
        idx = torch.topk(scores, k=k, largest=True).indices
    else:
        idx = torch.randperm(m, device=M.device)[:k]

    sub = M[idx]                   # [k, n] — shrunken matrix entering Newton-Schulz!
    orth = newton_schulz_fn(sub)   # [k, n] orthonormalized submatrix
    # Error feedback: keep residual information, decay selected slice by mu
    M[idx] = M[idx] * mu
    update = torch.zeros_like(M)
    update[idx] = orth
    return update
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Checkpoint compatibility (error-feedback state):** Unlike vanilla SGD/Adam, Dion/Dion2's momentum buffer carries **unapplied residual updates**. Dropping or failing to shard-sync `M` (and `Q` in Dion) on resume introduces an abrupt step jump. Save all auxiliary optimizer tensors explicitly.
- **Wrong norm pairing on embeddings / LM head:** Like Muon, apply Dion/Dion2 **strictly to hidden 2D linear layers** (`q/k/v/o`, `gate/up/down`). Keep `wte`, `lm_head`, RMSNorm scales, and biases on AdamW (`scalar_opt`).
- **Rank/fraction too small:** Setting `select_frac < 0.1` (Dion2) or rank fraction `< 0.1` (Dion) increases staleness between visits to low-magnitude rows/singular directions, slightly slowing late-stage convergence. `0.25–0.50` is the sweet spot.
- **Scale factor mismatch vs. Muon/AdamW:** Follow `muon-rms-matching-and-split-qkv` scaling (`sqrt(max(out, in))` / RMS matching) so hidden matrix step sizes remain invariant across widths and match AdamW layers cleanly.

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `rank_fraction` (Dion) | `0.25` | `0.125 – 0.50` | Trades communication/FLOPs smoothly against full-rank Muon update fidelity. |
| `select_frac` (Dion2) | `0.25 – 0.50` | `0.125 – 0.50` | Halves or quarters Newton-Schulz FLOPs immediately; works with FSDP shard-local selection. |
| `select_mode` (Dion2) | `"l1"` (or `"random"`) | `"l1"`, `"random"` | Paper shows even uniform random selection performs remarkably close to L1-norm selection. |
| `mu` (momentum / EF decay) | `0.95` | `0.90 – 0.98` | Lower `mu` flushes residuals faster when batch sizes are very large. |

## 100-Step Smoke Test

1. Set `select_frac = 1.0` in Dion2 and confirm loss trajectory matches baseline `muon-optimizer` closely over 100 steps.
2. At `select_frac = 0.25`, check optimizer step wall-clock time drops materially compared to `select_frac = 1.0` while row-selection coverage over 10–20 steps touches nearly all rows (no dead rows permanently ignored).
3. Monitor `orth @ orth.T` norm error (or singular values of `orth`) — confirm no NaN/Inf in BF16 Newton-Schulz / Cholesky-QR.

## When NOT to Use

- Do **not** bother with Dion's complex distributed power iteration for single-node/small runs (`< 500M` params) where full-matrix Newton-Schulz in `muon-optimizer` already takes `< 2%` of step time.
- Avoid applying to 1D norms, embeddings, or final classifier heads where row-wise / coordinate-wise AdamW scaling outperforms matrix orthonormalization.
