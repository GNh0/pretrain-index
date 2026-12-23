---
id: contamination-filtered-checkpoint-perplexity-eval
name: "Contamination-Filtered Checkpoint Perplexity Evaluation"
category: eval-and-diagnostics
modalities: [text]
era: 2026
summary: "Screen documents using corpus overlap and abrupt category-relative loss changes across checkpoints. Freeze one retained set before comparing base models."
optimizes: [sample-efficiency, compute-efficiency]
evidence_tier: T3_production_adopted
hardware_backends: [hardware-agnostic]
scale_regimes: [large]
trades_off: [systems-throughput]
blast_radius: data-pipeline
symptoms_addressed: [val-downstream-mismatch]
scaling_verdict: regime-dependent
edges:
  requires: []
  synergizes_with:
    - bpb-and-scaling-ladder-evals
    - domain-stratified-perplexity-paloma
    - midrun-branching-annealing-ab-eval
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "INTELLECT-5-mini: Automating Pretraining Research"
    date: "2026-12"
    scale:
      params_total: "87B"
      params_active: "3.6B"
      tokens: "5.5T"
      hardware: "1,024 H100s (training)"
    outcome: neutral
    metric: "retained_documents"
    delta: "5,525 of 7,500 retained, including 894 of 2,000 code files, after combined checks."
    notes: "82 checkpoints of INTELLECT-5-mini supplied the trajectory. All 28 base models used the same mask. Counts combine overlap and anomaly exclusions."
    source_url: https://www.primeintellect.ai/blog/pretraining-intellect-5-mini
    locator: "Checking for memorization, opening three paragraphs"
sources:
  - title: "INTELLECT-5-mini: Automating Pretraining Research"
    url: https://www.primeintellect.ai/blog/pretraining-intellect-5-mini
    kind: blog
  - title: "UncheatableEval-2026-10"
    url: https://huggingface.co/datasets/Jellyfish042/UncheatableEval-2026-10
    kind: docs
  - title: "Paloma: A Benchmark for Evaluating Language Model Fit"
    url: https://arxiv.org/abs/2312.10523
    kind: paper
  - title: "Investigating Data Contamination for Pre-training Language Models"
    url: https://arxiv.org/abs/2401.06059
    kind: paper
---

## Mechanism

A fresh document can contain an old passage. Search the training corpus for exact and partial matches, then look for abrupt improvements even where the search finds nothing. Prime compared adjacent checkpoints within each category and excluded a document for a relative loss drop of at least 5% in any interval. An anomaly is grounds for conservative exclusion, not proof of memorization.

Use positive mean negative log-likelihoods on identical scored bytes. For each interval, divide the document's new-to-old loss ratio by the typical ratio for its category. Paloma motivates domain-specific reporting. The controlled contamination study listed below examines limitations of n-gram criteria. Prime supplies the trajectory rule.

## Minimal Clean-Room Pseudocode

One possible implementation uses the log-space median described in Prime's related-document analysis. Supply one category at a time, with losses shaped `[checkpoints, documents]` and a Boolean overlap vector. Compute the reference before excluding any documents.

```python
import numpy as np


def retained(loss, overlap, drop=0.05):
    loss = np.asarray(loss, dtype=np.float64)
    if not np.isfinite(loss).all() or (loss <= 0).any():
        raise ValueError("expected positive finite losses")
    ratio = loss[1:] / loss[:-1]
    typical = np.exp(np.median(np.log(ratio), axis=1, keepdims=True))
    suspect = (ratio <= (1 - drop) * typical).any(axis=0)
    return ~(np.asarray(overlap, dtype=bool) | suspect)
```

## Hyperparameter Knobs & Safe Defaults

Predeclare checkpoint spacing, category definitions and overlap criteria. Start with Prime's 5% threshold and publish retention by category under nearby cutoffs. Freeze document IDs, formatting, context and byte spans for every model. Track raw and filtered bits per byte separately.

## 100-Step Smoke Test

Score a fixed category throughout 100 steps. In a copy of the trace, reduce every document loss uniformly, then halve one document's loss for one interval. Verify only the outlier and a separately marked overlap disappear. Restore the outlier's loss at the next checkpoint and verify exclusion persists. Check identical retained byte counts across tokenizers.

## Tradeoffs, Failure Modes & Scale Behavior

Short documents and small categories give noisy ratios. Sparse checkpoints can miss transient drops, while more intervals create more opportunities for false alarms. Filtering on one model can disadvantage it and cannot screen all competitors' training sets.

For a second diagnostic, compare early and late edits within repositories. Prime used early 2025 and late 2026 commits across 17 repositories. API drift and compressibility remain confounders. Compare base models separately from post-trained models. If continued training on base-formatted text approximates a missing base, label the recovered result separately. Prime did not use recovery here.
