---
id: adamw-decoupled
name: AdamW (Decoupled Weight Decay)
category: optimizers
modalities:
  - modality-agnostic
era: 2017
summary: "Decouples L2 weight decay from Adam's adaptive second-moment gradient normalization so every parameter shrinks proportionally to its magnitude and learning rate rather than inverse gradient RMS."
optimizes:
  - sample-efficiency
  - stability
evidence_tier: T1_replicated_ablation
aliases:
  - AdamW
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
step_overhead: low
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - wsd-schedule
    - adam-beta2-095-eps-tuning
  conflicts_with: []
  evolved_from:
    - sgd-momentum-and-nesterov
observations:
  - source_label: "Decoupled Weight Decay Regularization (Loshchilov & Hutter)"
    date: "2017-11"
    scale:
      params_total: "ResNet / Transformer baselines"
      precision: "fp32"
    outcome: positive
    metric: "generalization_loss"
    delta: "Consistently outperformed coupled L2-Adam and decoupled optimal LR from WD tuning"
    notes: "Became the universal default baseline optimizer for foundation model pre-training from 2018 through 2024+."
    source_url: "https://arxiv.org/abs/1711.05101"
    locator: "Section 3-4, Figure 2"
sources:
  - title: "Decoupled Weight Decay Regularization"
    url: "https://arxiv.org/abs/1711.05101"
    kind: paper
---

## Mechanism

Classic Adam with L2 regularization adds `lambda * w` to the gradient *before* dividing by `sqrt(v_t) + eps`, causing parameters with large historical gradients to receive weaker effective regularization. AdamW applies weight decay directly to the weights (`w <- w - lr * wd * w`) outside the adaptive moment preconditioner.

## Minimal Clean-Room Pseudocode

```python
# Per-parameter step (conceptual; use fused AdamW in production)
m = beta1 * m + (1 - beta1) * grad
v = beta2 * v + (1 - beta2) * grad * grad
m_hat = m / (1 - beta1 ** step)
v_hat = v / (1 - beta2 ** step)
w = w * (1 - lr * weight_decay) - lr * m_hat / (v_hat.sqrt() + eps)
```

## Hyperparameter Knobs & Safe Defaults

- Standard LLM baseline (`>=1B`): `beta1=0.9`, `beta2=0.95`, `eps=1e-8`, `weight_decay=0.1`.
- Exclude 1D parameters (norms, biases) and often embeddings from weight decay.

## 100-Step Smoke Test

- Verify decoupled decay (`fused=True` or `foreach=True` `torch.optim.AdamW`), check FP32 master states, and confirm `||Δw|| / ||w||` sits roughly in `1e-4` to `1e-3` after warmup.

## Tradeoffs, Failure Modes & Scale Behavior

- Maintains two FP32 optimizer state buffers (`m`, `v`) per parameter (8 bytes/param + 4 bytes master weight), creating major HBM pressure without FSDP/ZeRO sharding.
- On 2D hidden weight matrices, orthogonalized matrix optimizers like `muon-optimizer` can now surpass AdamW in IsoFLOP efficiency, while AdamW remains standard for 1D params, embeddings, and lm_head.
