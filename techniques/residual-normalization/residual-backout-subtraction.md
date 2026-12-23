---
id: residual-backout-subtraction
name: "Residual Backout Subtraction Before lm_head"
category: residual-normalization
modalities:
  - text
  - multimodal
era: 2025
summary: "Caches the mid-depth residual stream state (around ~2/3 depth) and subtracts a learned scalar multiple (backout_lambda * x_backout) right before the final RMSNorm and lm_head, decoupling intermediate workspace/routing features from direct next-token prediction logits."
optimizes:
  - sample-efficiency
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - Residual Backout
  - Backout
  - x_backout Subtraction
scale_regimes:
  - tiny-speedrun
  - small-mid
scaling_verdict: untested-at-scale
trades_off: []
step_overhead: low
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires:
    - pre-ln-rmsnorm
  synergizes_with:
    - value-residual-learning
    - residual-skip-connections-and-unet-skips
  conflicts_with: []
  evolved_from:
    - residual-skip-connections-and-unet-skips
observations:
  - source_label: "modded-nanogpt Track 2 PR #139 (@snimu) & Track 1 PR #140 (Record #40)"
    date: "2025"
    scale:
      params_total: "~124M GPT-2 speedrun scale"
      precision: "bf16"
    outcome: positive
    metric: "speedrun_time_to_3_28_val_loss"
    delta: "Improved convergence speed by subtracting a learnable fraction of the ~2/3-depth residual stream right before the final norm and lm_head, setting Record #40"
    notes: "Adds only 1 learnable scalar parameter and negligible FLOPs/memory; subsequently adopted in karpathy/nanochat."
    source_url: "https://github.com/KellerJordan/modded-nanogpt/pull/139"
    locator: "PR #139 description & benchmark results"
  - source_label: "modded-nanogpt PR #140 (Track 1 integration)"
    date: "2025"
    scale:
      params_total: "~124M GPT-2 speedrun scale"
      precision: "bf16"
    outcome: positive
    metric: "replication"
    delta: "Replicated the Track 2 backout gain on the main modded-nanogpt Track 1 speedrun benchmark"
    notes: "Minimal code footprint: cache one tensor at ~2/3 depth, subtract lambda * x_backout before final norm."
    source_url: "https://github.com/KellerJordan/modded-nanogpt/pull/140"
    locator: "PR #140 diff & logs"
  - source_label: "karpathy/nanochat reference implementation"
    date: "2025"
    scale:
      params_total: "nanochat GPT architectures"
      precision: "bf16"
    outcome: positive
    metric: "codebase_adoption"
    delta: "Adopted residual backout subtraction directly inside the clean GPT forward loop alongside SmearGate and value residuals"
    notes: "Demonstrates clean composability in minimal modern pre-training repos."
    source_url: "https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py"
    locator: "GPT.forward"
assumptions:
  relies_on:
    - "Early and middle Transformer layers write workspace/routing features onto the residual highway that later layers consume but lm_head does not want directly added into final logits."
    - "Subtracting a scaled snapshot of mid-depth state frees late layers from spending capacity purely cancelling out earlier intermediate features."
  why_it_stalled: "Discovered in sub-1B speedrun/nanochat regimes in 2025; controlled ablations at 7B-70B frontier scale are still lacking."
sources:
  - title: "modded-nanogpt Track 2 PR #139 (Residual Backout by @snimu)"
    url: "https://github.com/KellerJordan/modded-nanogpt/pull/139"
    kind: pull_request
  - title: "modded-nanogpt PR #140 (Backout in Track 1)"
    url: "https://github.com/KellerJordan/modded-nanogpt/pull/140"
    kind: pull_request
  - title: "karpathy/nanochat — gpt.py"
    url: "https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py"
    kind: repository
---

## Problem & Motivation

Because a standard Transformer has **one shared additive residual highway**, early and middle layers face a conflicting dual mandate:
1. Write intermediate **workspace representations** (position flags, syntax buffers, induction keys, routing cues) needed by deeper attention/FFN layers.
2. Avoid polluting the final residual vector read directly by `RMSNorm -> lm_head` at layer `L`.

Without a way to erase workspace state, the final third of the network wastes measurable FFN/attention capacity just *subtracting out* earlier-layer scratchpad signals (a phenomenon often visible as negative cosine updates in late layers). **Residual Backout** gives the model an explicit, 1-parameter subtraction tap right before the output head.

## Mechanism & Clean-Room Architecture

During the forward pass over `L` layers:

1. At a chosen tap depth `l_backout ≈ int(2 * L / 3)` (typically right after block `l_backout`), save a reference to the residual tensor: `x_backout = x`.
2. Continue running the remaining blocks `l_backout + 1 .. L - 1` normally.
3. Immediately **before** the final `RMSNorm` and `lm_head`, subtract a learnable scalar multiple:
   `x = x - backout_lambda * x_backout`

Notice why `backout_lambda` is initialized at `0.0` (or small positive e.g. `0.5`—both work; `0.5` gives faster initial signal in nanochat/modded-nanogpt while `0.0` preserves exact step-0 baseline parity): because `x` contains `x_backout + delta_late`, subtracting `lambda * x_backout` lets the model smoothly attenuate or fully remove early-to-mid residual clutter before predicting next-token logits!

```python
import torch
import torch.nn as nn


class GPTWithBackout(nn.Module):
    """Minimal Transformer stack illustrating Residual Backout subtraction."""

    def __init__(self, blocks: nn.ModuleList, final_norm: nn.Module, lm_head: nn.Module):
        super().__init__()
        self.blocks = blocks
        self.final_norm = final_norm
        self.lm_head = lm_head
        # Tap around 2/3 depth (0-indexed: i == 7 taps after block 8 of 12)
        self.backout_layer = (2 * len(blocks)) // 3 - 1
        self.backout_lambda = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_backout = None
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i == self.backout_layer:
                x_backout = x
        if x_backout is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_backout
        return self.lm_head(self.final_norm(x))
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Do NOT subtract *after* `final_norm`:** Backout must happen *before* the final `RMSNorm`, so the normalized vector entering `lm_head` has clean unit-RMS scaling.
- **Exclude `backout_lambda` from weight decay:** It is a 1D/scalar residual coefficient; put it in the no-decay optimizer group (with AdamW, even when using Muon for 2D matrices).
- **Pipeline parallelism (`PP > 1`) caveat:** Caching `x_backout` across a pipeline stage boundary requires forwarding one extra `[B, T, d]` activation tensor directly to the final stage (negligible if `PP = 1`, minor skip-edge wiring if `PP > 1`).
- **Interaction with `attention-residuals-attnres` / `denseformer-depth-weighted-average`:** Those techniques already give the final norm/head learned access to cancel earlier layers via negative or selective weights, making backout largely redundant when stacked with them.

## Knobs & Hyperparameters

| Knob | Safe Default | Range / Notes | Effect |
| --- | --- | --- | --- |
| `backout_layer` | `(2 * L) // 3 - 1` (0-indexed) | `0.5 * L` to `0.75 * L` | Depth whose workspace state is subtracted (e.g., `i=7` taps after block 8 of 12) |
| `backout_lambda_init` | `0.5` or `0.0` | Learnable scalar (`0.0` = exact step-0 parity) | Initial subtraction coefficient |
| `weight_decay` | `0.0` | Strictly exclude | Prevents decaying learned backout back to zero |

## 100-Step Smoke Test

1. Verify `backout_lambda.grad` is non-zero and finite on step 1, and monitor its trajectory over 100 steps (typically settles positive, around `0.2 – 0.8`).
2. Compare `rms(x - lambda * x_backout)` against `rms(x)` right before `final_norm`: if backout is shrinking the stream by >10×, check for sign/init bugs or excessive LR on the scalar parameter.
3. Confirm peak memory adds only a single `[B, T, d]` activation buffer (negligible vs attention/FFN activations).

## When NOT to Use

- **Stacks already using `attention-residuals-attnres` or `denseformer-depth-weighted-average`:** Depth-wise residual mixing subsumes a single fixed backout tap.
- **Strict zero-skip pipeline parallelism setups:** If your PP runtime cannot pass a single skip activation from the 2/3-depth stage to the final stage, skip it.
