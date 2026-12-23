---
id: anvil-twin-rail-optimizer
name: ANVIL Twin-Rail Orthogonalized Optimizer (Fast + Slow Momentum + Slow-Gated Cautious WD)
hardware_backends: [hardware-agnostic, cuda-hopper-blackwell]
category: optimizers
modalities:
  - text
era: 2026
summary: "Bleeding-edge 2026 speedrun successor to Muon/NorMuon discovered in modded-nanogpt: splits momentum into coupled fast and slow rails, applies re-derived orthogonalization maps, and gates cautious weight decay strictly on the slow rail to drive 8xH100 3.28-loss GPT-2 training below 40 seconds."
optimizes:
  - compute-efficiency
  - sample-efficiency
  - systems-throughput
evidence_tier: T2_single_ablation
aliases:
  - ANVIL Optimizer
  - Twin-Rail Muon
scale_regimes:
  - tiny-speedrun
scaling_verdict: untested-at-scale
trades_off: []
step_overhead: high-unless-fused
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - cautious-weight-decay
    - polar-express-and-normuon
    - checkpoint-averaging-wsm
  conflicts_with: []
  evolved_from:
    - polar-express-and-normuon
    - cautious-weight-decay
observations:
  - source_label: "modded-nanogpt 2026 Speedrun Records (<40s on 8xH100)"
    date: "2026-10"
    scale:
      params_total: "124M"
      tokens: "<330M"
      seq_len: 1024
      precision: "bf16/fp8"
      hardware: "8xH100"
    outcome: positive
    metric: "wall_clock_to_3.28_val_loss"
    delta: "Surpassed NorMuon + Polar Express in controlled 8xH100 speedrun records, helping push total time to 3.28 FineWeb val loss under 40 seconds and under 330M tokens"
    notes: "Not yet publicly ablated at 7B-100B+ multi-trillion scale (untested-at-scale); high-value candidate for proxy-to-scale transfer testing!"
    source_url: "https://github.com/KellerJordan/modded-nanogpt"
    locator: "README techniques list & 2026 record log"
sources:
  - title: "modded-nanogpt"
    url: "https://github.com/KellerJordan/modded-nanogpt"
    kind: repository
---

## Mechanism

`muon-optimizer` and `polar-express-and-normuon` use a single momentum decay `beta`, forcing a single timescale tradeoff between fast local curvature responsiveness and smooth long-horizon direction averaging. **ANVIL** (developed in the 2026 `modded-nanogpt` community speedrun) introduces three tightly coupled upgrades:
1. **Twin-Rail Momentum (Fast + Slow):** Tracks both a fast-reacting gradient rail (`beta_fast`, capturing rapid local changes) and a slow smoothed rail (`beta_slow`, capturing persistent low-frequency descent directions) before blending them into the matrix update.
2. **Re-Derived Orthogonalization Maps:** Refines the low-precision BF16 polar polynomial coefficients (`Polar Express` lineage) tuned specifically for the singular-value distribution of twin-rail updates.
3. **Slow-Rail-Gated Cautious Weight Decay:** Instead of gating `cautious-weight-decay` on the noisy instantaneous step (`u_t * w >= 0`), gates shrinkage on the **slow momentum rail** (`m_slow * w >= 0`), preventing transient mini-batch sign flips from spuriously turning weight decay on and off!

## Minimal Clean-Room Pseudocode

```python
import torch

@torch.no_grad()
def twin_rail_cautious_wd_sketch(param, g, m_fast, m_slow, orth_fn, lr, wd, b_fast=0.85, b_slow=0.97, mix=0.5):
    m_fast.mul_(b_fast).add_(g, alpha=1.0 - b_fast)
    m_slow.mul_(b_slow).add_(g, alpha=1.0 - b_slow)
    blended = mix * m_fast + (1.0 - mix) * m_slow
    u = orth_fn(blended)
    # Gate cautious weight decay on the low-noise SLOW rail rather than instantaneous step!
    mask = (m_slow * param >= 0).to(param.dtype)
    param.add_(param * mask, alpha=-lr * wd)
    param.add_(u, alpha=-lr)
```

## Hyperparameter Knobs & Safe Defaults

- Keep ANVIL strictly on **2D hidden weight matrices** (just like Muon); retain `adamw-decoupled` (or sparse row-wise Adam) for embeddings, `lm_head`, and 1D parameters.
- When testing at `>= 1B` scale, pair with Moonlight's aspect-ratio RMS scaling (`0.2 * sqrt(max(rows, cols))`) and `qk-norm` / `qk-clip-muonclip`.

## 100-Step Smoke Test

- Compare twin-rail slow-gated CWD vs single-rail CWD on a `124M–300M` proxy: monitor slow-rail mask flip frequency (should be far smoother step-to-step than instantaneous CWD) and confirm zero BF16 orthogonalization NaNs.

## Tradeoffs, Failure Modes & Scale Behavior

- **Memory tradeoff:** Maintaining two momentum rails (`m_fast`, `m_slow`) uses `2×` Muon's momentum state (matching AdamW's 2-state memory footprint on 2D matrices, still zero second-moment variance math).
- **Scale status (`untested-at-scale`):** Verified in ultra-competitive `124M / 330M-token` speedruns, not yet publicly validated at `10B–100B+ / 10T` scale—an ideal open transfer experiment for autonomous research agents!
