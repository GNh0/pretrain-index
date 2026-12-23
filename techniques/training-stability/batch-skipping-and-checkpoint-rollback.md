---
id: batch-skipping-and-checkpoint-rollback
name: Spike Recovery via Checkpoint Rollback & Deterministic Data-Batch Skipping
hardware_backends: [cuda-multi-node]
category: training-stability
modalities:
  - modality-agnostic
era: 2022
summary: "Operational frontier-run protocol: when an unrecoverable loss spike strikes mid-run, roll back 100-500 steps to the last healthy checkpoint and advance the deterministic dataloader past the offending 200-500 batches—neutralizing toxic data-state collisions without aborting a multi-million-dollar run."
optimizes:
  - stability
evidence_tier: T3_production_adopted
aliases:
  - Data Skipping
  - Checkpoint Rollback
  - PaLM Spike Recovery
scale_regimes:
  - large
  - frontier
scaling_verdict: large-scale-only
trades_off: []
blast_radius: optimizer-loop
symptoms_addressed:
  - loss-spike
  - grad-norm-explosion
edges:
  requires:
    - async-checkpointing-and-elastic-recovery
  synergizes_with:
    - silent-data-corruption-and-straggler-mitigation
    - training-telemetry-rank-entropy-update-norm
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "PaLM: Scaling Language Modeling with Pathways (Chowdhery et al., Google)"
    date: "2022-04"
    scale:
      params_total: "540B"
      tokens: "780B"
      precision: "bf16"
    outcome: positive
    metric: "spike_recovery_success"
    delta: "Recovered from ~20 major loss spikes on 540B by rolling back ~100 steps and skipping ~200-500 data batches; remarkably, re-evaluating those exact skipped batches alone did NOT reproduce the spike—proving spikes arise from rare weight-state × batch interactions"
    notes: "Became the canonical emergency playbook across OPT-175B, Bloom, Llama 3, and frontier clusters."
    source_url: "https://arxiv.org/abs/2204.02311"
    locator: "Section 5.1"
  - source_label: "OPT-175B Logbook (Zhang et al., Meta)"
    date: "2022-05"
    scale:
      params_total: "175B"
      tokens: "180B"
      precision: "fp16"
    outcome: mixed
    metric: "manual_interventions"
    delta: "Documented dozens of real-time restarts, LR reductions, Adam beta/epsilon tweaks, and batch skips in an unprecedented public training logbook"
    notes: "Showed that repeated rollbacks without fixing underlying root causes (e.g. FP16 underflow, missing QK-Norm, or high LR) only buy temporary relief."
    source_url: "https://arxiv.org/abs/2205.01068"
    locator: "Section 2.4"
sources:
  - title: "PaLM: Scaling Language Modeling with Pathways"
    url: "https://arxiv.org/abs/2204.02311"
    kind: report
  - title: "OPT: Open Pre-trained Transformer Language Models"
    url: "https://arxiv.org/abs/2205.01068"
    kind: report
---

## Mechanism

Even well-stabilized `100B+` runs can occasionally hit a rare catastrophic interaction between the current model weight trajectory and a weird micro-batch (e.g., 8K consecutive non-ASCII tokens, corrupted base64 dumps, or extreme repetition). Once a large spike injects massive gradients into Adam's `m_t` and `v_t`, simply continuing training often leaves the model permanently degraded ("irreversible spike").

**Rollback + Batch Skip Protocol:**
1. Detect an irreversible spike (loss jumps `> 0.5–1.0` nats above EMA baseline and fails to recover within `~20–50` steps, OR NaNs propagate across ranks).
2. First check pre-All-Reduce rank norms (`silent-data-corruption-and-straggler-mitigation`) to rule out a broken GPU!
3. Restore the last clean checkpoint `T_safe` (typically `100–500` steps prior, saved cheaply via `async-checkpointing-and-elastic-recovery`).
4. Fast-forward the deterministic dataloader index past the offending step window (`skip_steps ≈ 200–500`) and resume cleanly!

## Minimal Clean-Room Pseudocode

```python
# Deterministic dataloader resume with explicit bad-window skip offset
def resolve_resume_step(ckpt_step: int, skip_batches: int = 0) -> int:
    # Model weights & LR schedule resume at ckpt_step; dataloader skips ahead by skip_batches
    return ckpt_step + skip_batches
```

## Hyperparameter Knobs & Safe Defaults

- **Checkpoint retention ring buffer:** Keep the last `3–5` rolling checkpoints (`every 200–500 steps`) rather than overwriting `latest` in-place, so if a spike starts corrupting weights 300 steps before you notice, you still have a pristine pre-spike checkpoint!
- **Skip count:** Skipping `~200–500` batches out of `500,000+` total steps discards `< 0.1%` of tokens (zero measurable impact on final quality) while cleanly dodging the toxic trajectory resonance.

## 100-Step Smoke Test

- Practice a dry-run `--resume-from ckpt_50 --skip-data-steps 10` on a 100-step test job before launching any multi-week run—you never want to debug checkpoint-skip code at 3 AM while burning 1,024 GPUs!

## Tradeoffs, Failure Modes & Scale Behavior

- **Emergency bandage, NOT a cure:** Modern 2024–2026 architectures (`qk-norm`, `z-loss`, `adam-beta2-095-eps-tuning`, `adaptive-grad-clipping-zclip`, `qk-clip-muonclip`) eliminate the vast majority of the spikes that plagued 2022 PaLM/OPT runs (DeepSeek-V3 and Kimi K2 both reported **zero** irrecoverable loss spikes across `14.8T–15.5T` tokens!). Still keep rollback+skip wired into your cluster runner as an operational seatbelt.
