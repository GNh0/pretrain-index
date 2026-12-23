---
id: qk-norm
name: Query-Key Normalization (QK-Norm)
category: attention-mechanisms
modalities:
  - text
  - vision
  - multimodal
era: 2023
summary: "Normalizes projected queries and keys to reduce attention logit growth. The bound depends on the normalization axes, affine gains and attention scale."
optimizes:
  - stability
evidence_tier: T1_replicated_ablation
aliases:
  - QK-LayerNorm
  - QK-RMSNorm
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
step_overhead: low
blast_radius: local-module
symptoms_addressed:
  - logit-explosion
  - loss-spike
  - grad-norm-explosion
edges:
  requires: []
  synergizes_with:
    - z-loss
    - muon-optimizer
    - pre-ln-rmsnorm
  conflicts_with: []
  evolved_from:
    - pre-ln-rmsnorm
observations:
  - source_label: "Scaling Vision Transformers to 22B (Dehghani et al.)"
    date: "2023-02"
    scale:
      params_total: "8B (with/without QK-Norm stability comparison; adopted in the 22B model)"
      precision: "bf16"
    outcome: positive
    metric: "training_stability"
    delta: "Eliminated training divergence caused by extreme attention logits (>1e4) without hurting ImageNet/transfer accuracy"
    notes: "Originally introduced in large-scale ViT pre-training and rapidly adopted across LLM and multimodal stacks."
    source_url: "https://arxiv.org/abs/2302.05442"
    locator: "Section 2 (QK Normalization), Figure 1; Appendix B, Figure 11"
  - source_label: "2 OLMo 2 Furious (AllenAI)"
    date: "2024-12"
    scale:
      params_total: "7B-32B"
      tokens: "4T-6T"
      precision: "bf16"
    outcome: positive
    metric: "loss_spike_rate"
    delta: "The gradient spike score fell from 0.108 to 0.069 with reordered normalization and QK-Norm together."
    notes: "The comparison does not isolate QK-Norm."
    source_url: "https://arxiv.org/abs/2501.00656"
    locator: "Section 3.3.2, Figure 7"
  - source_label: "modded-nanogpt speedrun (Keller Jordan et al.)"
    date: "2024-10"
    scale:
      params_total: "124M"
      tokens: "10B"
      seq_len: 1024
      precision: "bf16"
    outcome: positive
    metric: "val_loss"
    delta: "The record combines QK-Norm with changes to embeddings, activations and initialization."
    notes: "No separate QK-Norm time or LR ablation is reported here."
    source_url: "https://github.com/KellerJordan/modded-nanogpt"
    locator: "README record log"
sources:
  - title: "Scaling Vision Transformers to 22 Billion Parameters"
    url: "https://arxiv.org/abs/2302.05442"
    kind: paper
  - title: "2 OLMo 2 Furious"
    url: "https://arxiv.org/abs/2501.00656"
    kind: report
  - title: "modded-nanogpt"
    url: "https://github.com/KellerJordan/modded-nanogpt"
    kind: repository
---

## Mechanism

Normalizing projected Q and K limits how much projection norm growth can sharpen attention. For unit-RMS vectors of head width `D`, the Cauchy–Schwarz bound on `abs(q @ k) / sqrt(D)` is `sqrt(D)`. Learned gains, biases, temperature and extra positional scaling change that bound.

## Minimal Clean-Room Pseudocode

```python
import torch.nn.functional as F

def apply_qk_norm(q, k, q_norm=None, k_norm=None, eps=1e-6):
    # [batch, sequence, heads, head_dim], possibly different Q and KV head counts
    if q.size(-1) != k.size(-1) or (q_norm is None) != (k_norm is None):
        raise ValueError("Check head widths and paired norm modules")
    if q_norm is not None:
        return q_norm(q), k_norm(k)
    def normalize(x):
        return F.rms_norm(x.float(), (x.size(-1),), eps=eps).to(x.dtype)
    return normalize(q), normalize(k)
```

## Practitioner Gotchas

Normalize along head width before RoPE for this layout. The reduction over a flattened projection is a different operation. Plain RMS scaling commutes with an orthogonal rotation, while dimension-specific gains generally do not. Pass normalized Q/K to scaled dot-product attention with the intended scale exactly once. Avoid materializing full attention scores for diagnostics at long context.

## Hyperparameter Knobs & Safe Defaults

Start with parameter-free RMSNorm or register two separate `nn.RMSNorm(head_dim, eps=1e-6)` modules in the parent constructor. These share gains across heads and add `2 * head_dim` parameters. Benchmark the two reductions and casts against a fused projection/rotation path.

## 100-Step Smoke Test

Check the last-axis RMS for nonzero inputs and sampled pre-mask scores against the parameter-free bound within dtype tolerance. Track gain norms, attention entropy and gradient spikes with learned scales.

## When NOT to Use

Avoid retrofitting a trained attention block without checking temperature and retrieval quality. Skip extra reductions if logits are stable and profiling shows no benefit at matched wall time.
