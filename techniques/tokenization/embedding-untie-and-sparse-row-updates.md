---
id: embedding-untie-and-sparse-row-updates
name: Mid-Run Embedding/lm_head Untying & Sparse Row-Wise Embedding Updates
category: tokenization
modalities:
  - text
  - multimodal
era: 2026
summary: "Separates input and output tables to specialize their weights. Sparse row updates can reduce traffic on input-only tables when few rows are active."
optimizes:
  - systems-throughput
  - sample-efficiency
evidence_tier: T4_practitioner_lore
aliases:
  - Mid-Run Untying
  - Sparse Row-Wise Embedding Adam
  - Embedding Gradient Accumulation
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off: [downstream-inference]
step_overhead: moderate
blast_radius: optimizer-loop
symptoms_addressed:
  - low-mfu
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - fused-chunked-cross-entropy
    - engram-and-hashed-ngram-memory
    - adamw-decoupled
  conflicts_with: []
  evolved_from:
    - bpe-and-vocab-scaling
observations:
  - source_label: "modded-nanogpt 2025-2026 Speedrun Techniques (Mid-Run Untying + Sparse Row Updates)"
    date: "2026-06"
    scale:
      params_total: "124M (50K vocab + 84.6M hashed n-gram table)"
      tokens: "<330M"
      precision: "bf16/fp8"
    outcome: positive
    metric: "recipe_adoption"
    delta: "The recipe lists untying at two thirds of training and sparse updates with one second moment per active row."
    notes: "The log combines multiple changes. It does not establish a general split time or an isolated throughput gain."
    source_url: "https://github.com/KellerJordan/modded-nanogpt"
    locator: "README techniques list"
sources:
  - title: "modded-nanogpt"
    url: "https://github.com/KellerJordan/modded-nanogpt"
    kind: repository
---

## Mechanism

Tying the output projection to the input embedding shares one `[V, d]` parameter. Dense softmax sends gradients to almost every row, even if few distinct IDs occur as inputs. Untying creates an input-only table eligible for sparse gradients. It also adds `V * d` parameters. At width 4096 this is 1,048,576 weights for a 256-byte vocabulary versus 524,288,000 for 128,000 tokens, before gradients and optimizer state. Output projection FLOPs are unchanged.

## Minimal Clean-Room Pseudocode

This single-process example assumes a tied dense embedding and a standard AdamW optimizer. Call between updates after clearing gradients with `set_to_none=True`. It starts fresh head moments and retains the original shared history on the input side.

```python
import torch
from torch import nn

@torch.no_grad()
def untie_lm_head_mid_run(embedding, lm_head, optimizer):
    shared = embedding.weight
    if shared is not lm_head.weight or embedding.sparse or not shared.requires_grad:
        raise ValueError("Expected a trainable tied dense embedding")
    if shared.grad is not None:
        raise ValueError("Finish the step and clear gradients before untying")
    group, = [g for g in optimizer.param_groups if any(p is shared for p in g["params"])]
    head = nn.Parameter(shared.detach().clone())
    group["params"].append(head)  # same group LR, decay and scheduler
    lm_head.weight = head
    return head
```

## Practitioner Gotchas

Save the tying flag and restore the same parameter identities and group ordering before loading optimizer state. Check that checkpoint loaders do not retie automatically. For DDP, sharded or compiled models, plan the change at a reconstruction boundary so hooks, shards, graphs and optimizer state refer to the new parameters.

Sparse lookup is a separate change. Use `nn.Embedding(..., sparse=True)` with a compatible optimizer such as `SparseAdam` on that table only. Stock AdamW rejects sparse gradients. SparseAdam still allocates dense moments and differs from a custom scalar-per-row accumulator. Coalesce duplicate row gradients before squaring them and combine contributions from all ranks. Skipping untouched rows changes momentum and decay semantics.

## Hyperparameter Knobs & Safe Defaults

Compare tied, untied from initialization and a late split at the same token budget. Account for model size and serving memory. The moderate rating reflects the extra dense table update. Sparse gains depend on the global unique-row fraction and communication backend.

## 100-Step Smoke Test

Check unchanged logits immediately after cloning in evaluation mode, distinct storage and exactly one optimizer reference per weight. After another step, verify both weights receive gradients and diverge. Test checkpoint reload.

## When NOT to Use

Stay tied if the added table crowds out useful hidden capacity. Skip sparse exchange when most rows are active or the table still receives dense softmax gradients.
