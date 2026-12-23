---
id: checkpoint-averaging-wsm
name: Checkpoint Averaging, Model Souping & WSM (Warmup-Stable-and-Merge)
category: schedules-batching
modalities:
  - modality-agnostic
era: 2024
summary: "Averages nearby snapshots of a training trajectory or compatible branches from a common checkpoint. Evaluate the merge against the individual checkpoints before adoption."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Model Souping
  - WSM
  - Tail Weight Averaging
  - LAWA
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: [systems-throughput]
step_overhead: low
blast_radius: config-only
symptoms_addressed:
  - late-stage-plateau
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - wsd-schedule
    - adamw-decoupled
    - muon-optimizer
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "WSM: Decay-Free Learning Rate Schedule via Checkpoint Merging (ICLR 2026)"
    date: "2025-07"
    scale:
      params_total: "1B-8B LLMs"
      precision: "bf16"
    outcome: positive
    metric: "downstream_benchmarks_and_val_loss"
    delta: "Matched or beat WSD decay on MATH, HumanEval, and MMLU-Pro without decaying LR by merging checkpoints across the trailing stable window; merge duration proved more critical than checkpoint spacing"
    notes: "The analysis relates cooldown and checkpoint weighting under model assumptions."
    source_url: "https://arxiv.org/abs/2507.17634"
    locator: "Section 3-5, Table 1-2"
  - source_label: "2 OLMo 2 Furious (AllenAI Cooldown Souping)"
    date: "2025-01"
    scale:
      params_total: "7B"
      tokens: "50B per mid-training branch"
      precision: "bf16"
    outcome: positive
    metric: "downstream_eval_average"
    delta: "Averaging three runs with different data order improved the reported aggregate score over the best single checkpoint across six mixes."
    notes: "Individual task scores can regress. Compare each target metric before accepting a merge."
    source_url: "https://arxiv.org/abs/2501.00656"
    locator: "Section 4, Table 14"
  - source_label: "modded-nanogpt speedrun (Tail EMA + Raised LR Floor)"
    date: "2026-06"
    scale:
      params_total: "124M"
      tokens: "<350M"
      precision: "bf16"
    outcome: positive
    metric: "wall_clock_to_3.28_val_loss"
    delta: "The training recipe pairs tail EMA with a raised LR floor."
    notes: "This combined change does not isolate the effect of averaging."
    source_url: "https://github.com/KellerJordan/modded-nanogpt"
    locator: "README techniques list"
sources:
  - title: "WSM: Decay-Free Learning Rate Schedule via Checkpoint Merging for LLM Pre-training"
    url: "https://arxiv.org/abs/2507.17634"
    kind: paper
  - title: "2 OLMo 2 Furious"
    url: "https://arxiv.org/abs/2501.00656"
    kind: report
  - title: "modded-nanogpt"
    url: "https://github.com/KellerJordan/modded-nanogpt"
    kind: repository
---

## Mechanism

Averaging nearby weights can reduce noise if checkpoints remain in a shared low-loss region. WSM averages a trailing window of a run. A branch merge averages compatible descendants of a common checkpoint. A running EMA gives more weight to recent updates. All three need validation against the live model.

## Minimal Clean-Room Pseudocode

Use independent, immutable snapshots of the same architecture. This streaming uniform mean keeps the latest non-floating buffers and assumes real floating weights. Use a separate policy for running statistics.

```python
import torch

@torch.no_grad()
def merge_checkpoints_fp32(state_dicts):
    mean = {}
    for count, state in enumerate(state_dicts, 1):
        if count > 1 and state.keys() != mean.keys():
            raise ValueError("Checkpoint keys changed")
        for key, x in state.items():
            if count > 1 and mean[key].shape != x.shape:
                raise ValueError("Checkpoint shape changed")
            if not x.is_floating_point():
                mean[key] = x.clone()
            elif count == 1:
                mean[key] = x.float().clone()
            else:
                mean[key].lerp_(x.float(), 1 / count)
    if not mean:
        raise ValueError("No model weights")
    return mean
```

## Practitioner Gotchas

`model.state_dict()` holds references. Serialize snapshots or clone tensors before training resumes. Load the merged result with `strict=True` into a separate evaluation model and call `eval()`. Refresh BatchNorm statistics if applicable. Keep the live optimizer and training weights together for resume.

**EMA readiness.** Never blindly swap in a cold shadow or one dominated by early training. Start from a late live copy during cooldown or use bias correction for a zero-initialized EMA. Bias correction alone cannot remove stale early signal. Verify shadow-versus-live validation parity on identical batches before keeping the candidate.

## Hyperparameter Knobs & Safe Defaults

Vary the time span before increasing snapshot density. The low rating assumes occasional snapshots and an offline merge. Synchronous host copies or unfused updates every step can move cost into the moderate range. Count storage, bandwidth and branch training separately.

## 100-Step Smoke Test

Save independent states at updates 80, 85, 90, 95 and 100. Check one tensor against a stacked FP32 mean, preserve integer counters and evaluate both the merge and final checkpoint. Verify live weights are unchanged.

## When NOT to Use

Avoid averaging independently initialized runs, mismatched parameter layouts or checkpoints across abrupt domain shifts unless interpolation tests show compatible losses.
