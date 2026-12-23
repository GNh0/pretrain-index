---
id: z-loss
name: Output Softmax z-Loss Regularization
category: objectives-losses
modalities:
  - text
  - multimodal
era: 2022
summary: "Penalizes the squared log partition of the output softmax to discourage common-mode drift in vocabulary logits."
optimizes:
  - stability
evidence_tier: T3_production_adopted
aliases:
  - output-z-loss
  - auxiliary-z-loss
  - softmax-z-loss
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: large-scale-only
trades_off: [systems-throughput]
step_overhead: low
blast_radius: local-module
symptoms_addressed:
  - loss-spike
  - logit-explosion
edges:
  requires: []
  synergizes_with:
    - qk-norm
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "2 OLMo 2 Furious (AllenAI)"
    date: "2025-01"
    scale:
      params_total: "7B-32B"
      tokens: "4T-6T"
      precision: "bf16"
    outcome: positive
    metric: "logit_drift"
    delta: "OLMo 2 adopted output z-loss. Fused and reference implementations agreed on forward loss but differed in backward behavior."
    notes: "Table 1 lists 1e-5 while Section 3.3.3 describes 1e-4. Verify the training configuration before reproducing."
    source_url: "https://arxiv.org/abs/2501.00656"
    locator: "Table 1, Section 3.3.3 and Figure 8"
  - source_label: "Chameleon: Mixed-Modal Early-Fusion Foundation Models (Meta)"
    date: "2024-05"
    scale:
      params_total: "7B & 34B"
      precision: "bf16"
    outcome: positive
    metric: "logit_drift_and_stability"
    delta: "Applied output softmax z-loss with coeff 1e-5 (alone on 34B, with dropout on 7B) to prevent mixed-modal logit divergence"
    notes: "Part of a broader stability recipe."
    source_url: "https://arxiv.org/abs/2405.09818"
    locator: "Section 2.3 (Stability), Figure 6c"
sources:
  - title: "2 OLMo 2 Furious"
    url: "https://arxiv.org/abs/2501.00656"
    kind: report
  - title: "Chameleon: Mixed-Modal Early-Fusion Foundation Models"
    url: "https://arxiv.org/abs/2405.09818"
    kind: paper
---

## Mechanism

Cross-entropy is invariant to a common shift of vocabulary logits. Adding `z_coeff * logsumexp(logits)**2` per valid token penalizes drift of the log partition. Its gradient adds `2 * z_coeff * log_z * softmax(logits)`. The penalty can change relative predictions and does not force the mean logit to zero.

## Minimal Clean-Room Pseudocode

This reference uses one FP32 log partition for both terms and assumes hard labels with no smoothing. Targets already align to the prediction positions.

```python
import torch

def cross_entropy_with_z_loss(logits, targets, z_coeff=1e-5, ignore_index=-100):
    if logits.shape[:-1] != targets.shape:
        raise ValueError("Expected one target per logit vector")
    valid = targets.ne(ignore_index)
    ids = targets.masked_fill(~valid, 0)
    x = logits.float()
    log_z = torch.logsumexp(x, dim=-1)
    correct = x.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    per_token = (log_z - correct) + z_coeff * log_z.square()
    return per_token.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)
```

## Practitioner Gotchas

Use integer `torch.long` targets. Exclude padding from both terms and normalize by the global valid-token count when accumulating across unequal microbatches or ranks. The example returns differentiable zero for an all-ignored batch. Skip an entirely empty global update to avoid unintended decay.

The low rating assumes reuse of the CE reduction. A separate full-vocabulary FP32 copy or second reduction can be expensive. With vocabulary sharding compute the global log partition using a distributed maximum and sum. Verify fused gradients as well as forward loss, especially across precision changes (OLMo 2, Figure 8).

## Hyperparameter Knobs & Safe Defaults

Test `1e-5` and `1e-4` against zero. Keep the output coefficient separate from any router penalty. Report perplexity from unregularized cross-entropy.

## 100-Step Smoke Test

At zero coefficient compare loss and gradients with PyTorch cross-entropy on a padded batch containing valid tokens. Add a constant to every logit and check that only the penalty changes. Track held-out CE, log partition and the penalty separately.

## When NOT to Use

Skip the penalty when log partitions are stable and it worsens held-out CE or forces a costly loss-kernel fallback. It cannot repair attention logit explosion inside the network.
