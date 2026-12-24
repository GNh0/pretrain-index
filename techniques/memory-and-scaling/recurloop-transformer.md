---
id: recurloop-transformer
name: "Recurloop Transformer: Asymmetric Cross-Token Feedback in a Looped Backbone"
category: memory-and-scaling
modalities: [text]
era: 2026
summary: "Recurloop passes the previous position's hidden state from one sequence pass to the next. A looped Transformer receives two input streams, one with the original token embedding and one with gated feedback added."
optimizes: [sample-efficiency, downstream-inference]
evidence_tier: T2_single_ablation
aliases: [Recurloop]
scale_regimes: [tiny-speedrun, small-mid]
scaling_verdict: untested-at-scale
trades_off: [systems-throughput]
blast_radius: optimizer-loop
edges:
  synergizes_with: [hyper-connections-mhc]
  evolved_from: [looped-latent-depth-transformers]
observations:
  - source_label: "Recurloop Transformer: Superposition Across Depth and Tokens"
    date: "2026-12"
    scale:
      params_total: "113M"
    outcome: negative
    metric: "validation cross-entropy"
    delta: "At matched training FLOPs, the plain Looped Transformer scored 2.098. Adding single-stream feedback raised loss to 2.102 with Recycler and 2.118 with Full-bandwidth."
    notes: "Constant learning rate after warmup. These are two direct adaptations on a single-stream backbone."
    source_url: "https://arxiv.org/abs/2612.03907"
    locator: "Section 3.2, Figure 3"
  - source_label: "Recurloop Transformer: Superposition Across Depth and Tokens"
    date: "2026-12"
    scale:
      params_total: "113M"
      tokens: "10B"
    outcome: positive
    metric: "validation cross-entropy"
    delta: "Routing all feedback to the second stream lowered loss from 2.091 (equal split) to 2.080 (augmented), a decrease of 0.011."
    notes: "Single seed. Both layouts use the same two-stream Dynamic Hyper-Connections backbone, gated projection and total feedback gain of 0.3."
    source_url: "https://arxiv.org/abs/2612.03907"
    locator: "Section 3.3, Figure 4b, Table 10.1"
  - source_label: "Recurloop Transformer: Superposition Across Depth and Tokens"
    date: "2026-12"
    scale:
      params_total: "1.3B"
      tokens: "130B each"
      seq_len: 8192
    outcome: positive
    metric: "validation cross-entropy"
    delta: "At equal token counts, Recurloop scored 1.30 versus 1.33 for Looped."
    notes: "Recurloop used about 2.12 times the training FLOPs (6997 vs. 3305 in units of 1e18 FLOPs). The Looped baseline lacks both Dynamic Hyper-Connections (HC) and cross-token feedback."
    source_url: "https://arxiv.org/abs/2612.03907"
    locator: "Table 1 (1.3B, Tokens), Table 8.2, Section 5.4"
  - source_label: "Recurloop Transformer: Superposition Across Depth and Tokens"
    date: "2026-12"
    scale:
      params_total: "1.3B"
      tokens: "130B unique tokens, 130B processed by Recurloop and 275B by Looped"
      seq_len: 8192
    outcome: positive
    metric: "Extended46 and validation cross-entropy"
    delta: "At matched training FLOPs, Recurloop scored 37.09 versus 27.33 for Looped on Extended46 (+9.76 points). Both validation losses round to 1.30."
    notes: "Looped repeats the fixed dataset to match training FLOPs. It lacks both Dynamic HC and cross-token feedback, so the score gap cannot isolate the effect of feedback. Extended46 is a chance-centered multiple-choice score."
    source_url: "https://arxiv.org/abs/2612.03907"
    locator: "Sections 5.1-5.2, Table 1 (1.3B, FLOPs), Table 8.2, Section 5.4"
sources:
  - title: "Recurloop Transformer: Superposition Across Depth and Tokens"
    url: "https://arxiv.org/abs/2612.03907"
    kind: paper
  - title: "zgcagi/Recurloop"
    url: "https://github.com/zgcagi/Recurloop"
    kind: repository
---

## Mechanism

A looped Transformer (`looped-latent-depth-transformers`) applies a shared core repeatedly at each position. Recurloop adds a second loop across tokens (Section 4.1). For example, on pass 2, position 8 receives the final hidden state of position 7 from pass 1. Since pass 1 has already computed all those states, pass 2 can process every position in parallel.

The key choice is **where the feedback enters**. Let `e` be the current embedding and `a` the projected previous state, gated by the current token and rescaled to its embedding RMS. The two inputs are `[e, e + 0.3a]`. The first stream starts with the embedding alone. Dynamic Hyper-Connections then mix both streams around attention and feedforward sublayers. The equal-split control starts both streams at `e + 0.15a`, keeping the total feedback gain fixed (Figure 4b).

## Minimal Clean-Room Pseudocode

This NumPy example implements the input transformation and the right shift from the previous pass (Section 4.1, Eqs. 2 and 4). Use FP32 inputs and projection matrices. During training, detach the embedding RMS used for rescaling and keep gradients through the previous pass.

```python
import numpy as np

def stream_inputs(e, prev, starts, U, G, alpha=0.3, eps=1e-5):
    # e, prev: [B, L, D]. starts: bool [B, L]. U, G: [D, D].
    # prev is None on pass 1. Add training jitter to prev before calling.
    def rms(x):
        return np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)

    if prev is None:
        return np.stack([e, e], axis=2)
    z = np.zeros_like(prev)
    z[:, 1:] = prev[:, :-1]
    z[starts] = 0
    gate = 1 / (1 + np.exp(-((e / rms(e)) @ G.T)))
    f = (z @ U.T) * gate
    a = rms(e) * (f / rms(f))
    return np.stack([e, e + alpha * a], axis=2)  # [B, L, 2, D]
```

## Hyperparameter Knobs & Safe Defaults

- **Passes vs. depth.** Repeat a cycle of seven two-pass updates and one three-pass update. Each pass runs the shared core multiple times. Backpropagate through at most the last four core iterations per pass and preserve the feedback path between passes.
- **Loss.** Average next-token cross-entropy over passes 2 through K. Pass 1 gets its gradient through feedback alone. During training, add uniform noise in `[-0.02, 0.02]` before shifting the states. Disable it at evaluation.
- **Feedback gain.** Start with the paper's 0.3. In the 113M sweep, 0.1 gave lower validation loss, while 0.3 gave better QA bits per byte (Figure 4c).

## 100-Step Smoke Test

1. Pack two documents per sequence. Check that both inputs equal the embedding on pass 1 and at every document start on later passes.
2. Disable jitter and fix the embeddings. Perturb only the previous pass's state at position 7. Before the backbone, only stream 2 at position 8 should change. If position 8 starts a document, neither stream should change anywhere.
3. On a two-pass update, retain the gradient of the first pass's output. Check for a finite, nonzero gradient at an interior position from the second-pass loss. Over 100 updates, check the pass schedule and verify that the three-pass loss equals the mean of the last two losses.

## Tradeoffs, Failure Modes & Scale Behavior

At 113M, both single-stream feedback variants increased loss relative to the plain looped model. On a two-stream backbone, routing feedback to one stream improved validation loss over splitting it equally.

**What the comparison isolates.** Recurloop uses unconstrained two-stream Dynamic Hyper-Connections (HC). The 1.3B Looped baseline lacks both Dynamic HC and cross-token feedback (Tables 1 and 8.2). At matched training FLOPs, the two models have the same validation loss to two decimal places. The Extended46 gain of 9.76 points measures the full model difference.

Only the 400M study includes a Looped model with Dynamic HC alone (Loop + HC). In that experiment, adding Dynamic HC accounted for roughly one-third of the validation loss reduction over plain Looped, and adding feedback accounted for the remaining two-thirds (Section 5.4, Figure 8). This breakdown applies to the 400M loss comparison.

**Training depth.** For stability, the authors reduced the Poisson mean for core iterations per pass from μ = 8 at 113M and 400M to μ = 4 at 766M and 1.3B. The main evaluations used eight iterations per pass at every scale (Table 8.1).

**Decoding cost.** Extra passes cost compute per token. At generation time, Parallel KV batches the passes for each new token and keeps a separate KV cache per pass. With two passes this doubles KV storage relative to single-pass decoding. Single-pass decoding carries the latest state forward indefinitely, changing the feedback horizon seen in training (Section 4.2).
