---
# Required fields (8 total — minimum valid entry for any contributor or agent)
id: kebab-case-technique-id
name: Human-Readable Technique Name
category: attention-mechanisms # must match a category id in taxonomy.yaml
modalities:
  - text
era: 2024 # first public appearance year (integer)
summary: "1-2 crisp sentences explaining the mechanism, target bottleneck, and observed scale regime."
optimizes:
  - stability # sample-efficiency | compute-efficiency | systems-throughput | stability | downstream-inference
evidence_tier: T2_single_ablation # T1_replicated_ablation | T2_single_ablation | T3_production_adopted | T4_practitioner_lore | T5_hypothesis_untested

# Optional structured fields (enrich incrementally)
# Use IDs from taxonomy.yaml. Omission means portable. List alternative supported
# backends and remove hardware-agnostic for hardware-specific implementations.
hardware_backends: [hardware-agnostic]
secondary_categories: []
scale_regimes:
  - small-mid # tiny-speedrun | small-mid | large | frontier
scaling_verdict: scales-up # scales-up | small-scale-only | large-scale-only | regime-dependent | untested-at-scale
trades_off:
  - systems-throughput
blast_radius: local-module # config-only | local-module | optimizer-loop | distributed-kernel | data-pipeline
symptoms_addressed:
  - loss-spike

# Lite-graph edges (optional; every target must be a valid technique id)
edges:
  requires: []
  synergizes_with: []
  conflicts_with: []
  evolved_from: []

# Empirical observations (every quantitative claim must include source_url + locator)
observations:
  - source_label: "Paper / Repo / Experiment Name"
    date: "2024-06"
    scale:
      params_total: "7B"
      params_active: "7B"
      tokens: "1T"
      seq_len: 4096
      precision: "bf16"
    outcome: positive # positive | neutral | negative | mixed
    metric: "val_loss"
    delta: "-0.02 nats vs baseline"
    notes: "Brief condition summary."
    source_url: "https://arxiv.org/abs/0000.00000"
    locator: "Table 1, Section 3.2"

# Innovation archaeology (optional — helps agents spot expired blockers)
assumptions:
  relies_on: []
  why_it_stalled: ""

# Primary external sources (canonicalized automatically at build time)
sources:
  - title: "Primary Paper or Repository Title"
    url: "https://arxiv.org/abs/0000.00000"
    kind: paper # paper | repository | pull_request | blog | report | talk | post
---

## Mechanism

Explain clearly what changes mathematically and structurally.

## Minimal Clean-Room Pseudocode

```python
# Independent minimal PyTorch/NumPy-style snippet showing exact tensor shapes & precision casts.
```

## Hyperparameter Knobs & Safe Defaults

- Key knob(s), safe default ranges, and which other hyperparameters (LR, WD, init) must be retuned.

## 100-Step Smoke Test

- Exact cheap telemetry check to confirm the implementation is bug-free before scaling up.

## Tradeoffs, Failure Modes & Scale Behavior

- Where this breaks, negative results, and how behavior shifts across `<500M` vs `7B-70B` vs `100B+`.
