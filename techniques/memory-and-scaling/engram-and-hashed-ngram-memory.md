---
id: engram-and-hashed-ngram-memory
name: Engram Conditional Memory & Hashed N-Gram Lookup Tables
hardware_backends: [hardware-agnostic, cuda-hopper-blackwell]
category: memory-and-scaling
modalities:
  - text
  - multimodal
era: 2026
summary: "Adds an O(1) scalable parameter-lookup axis complementary to MoE by hashing normalized local N-grams (bigrams/trigrams) into massive off-HBM/sharded embedding tables fused via context-aware gating, relieving early layers from rote memorization and boosting both factual recall and reasoning."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - Engram
  - DeepSeek Engram
  - Hashed Bigram Trigram Table
  - Conditional Memory
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - systems-throughput
blast_radius: distributed-kernel
symptoms_addressed:
  - slow-convergence
  - long-context-degradation
edges:
  requires: []
  synergizes_with:
    - aux-loss-free-moe-balancing
    - multi-head-latent-attention
    - hyper-connections-mhc
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Conditional Memory via Scalable Lookup: Engram (DeepSeek-AI, ACL 2026)"
    date: "2026-01"
    scale:
      params_total: "27B (iso-param & iso-FLOP vs MoE baseline)"
      precision: "bf16/fp8"
    outcome: positive
    metric: "downstream_benchmarks_and_niah"
    delta: "At strictly equal params and FLOPs, Engram-27B beat MoE-27B on MMLU (+3.4), CMMLU (+4.0), BBH (+5.0), ARC-Challenge (+3.7), HumanEval (+3.0), MATH (+2.4), and Multi-Query NIAH (84.2 -> 97.0)"
    notes: "Uncovered a U-shaped sparsity allocation scaling law governing optimal parameter split between MoE experts and Engram memory tables; deterministic addressing permits host DRAM / NVMe prefetching."
    source_url: "https://doi.org/10.18653/v1/2026.acl-long.226"
    locator: "Section 3-5, Table 1-3"
  - source_label: "modded-nanogpt speedrun (Hashed Bigram + Trigram Table)"
    date: "2026-08"
    scale:
      params_total: "124M active + 65B hashed table (84.6M rows sharded across 8xH100)"
      tokens: "<330M"
      precision: "bf16"
    outcome: positive
    metric: "wall_clock_to_3.28_val_loss"
    delta: "Hashed bigram + trigram table with sign trick and sparse row-wise embedding updates accelerated FineWeb 3.28 speedrun below 40 seconds on 8xH100"
    notes: "Independently validates massive hashed n-gram memory at tiny-speedrun scale as well as 27B frontier scale."
    source_url: "https://github.com/KellerJordan/modded-nanogpt"
    locator: "README techniques list"
sources:
  - title: "Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models"
    url: "https://doi.org/10.18653/v1/2026.acl-long.226"
    kind: paper
  - title: "modded-nanogpt"
    url: "https://github.com/KellerJordan/modded-nanogpt"
    kind: repository
---

## Mechanism

Standard Transformers lack an `O(1)` lookup primitive, forcing early attention and FFN layers to burn depth and FLOPs memorizing static local phrases, idioms, and named entities. **Engram** introduces **conditional memory** alongside MoE's conditional computation:
1. **Tokenizer Normalization & Multi-Head N-Gram Hashing:** Canonicalize surface variants (whitespace/case) and hash local `2-gram` / `3-gram` token suffixes `(x_{t-1}, x_t)` and `(x_{t-2}, x_{t-1}, x_t)` through `K` independent prime-modulus hash heads into massive sparse embedding tables.
2. **Context-Aware Gating:** Concatenate retrieved static vectors `e_t` and gate them against the live contextual hidden state `h_t` via `alpha_t = sigmoid(RMSNorm(h_t) · RMSNorm(W_K e_t) / sqrt(d))` followed by a lightweight depthwise short conv before adding to the residual stream.
3. **Deterministic Prefetching:** Because lookup indices depend *only* on input token IDs (never on intermediate hidden states!), tables spanning hundreds of gigabytes can sit in CPU host DRAM and prefetch asynchronously over PCIe while earlier layers run.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn as nn

class HashedNGramMemory(nn.Module):
    def __init__(self, table_size: int, mem_dim: int, d_model: int, prime: int = 1315423911):
        super().__init__()
        self.table_size, self.prime = table_size, prime
        self.table = nn.Embedding(table_size, mem_dim)
        nn.init.zeros_(self.table.weight)
        self.w_k = nn.Linear(mem_dim, d_model, bias=False)
        self.w_v = nn.Linear(mem_dim, d_model, bias=False)
        self.norm_h = nn.RMSNorm(d_model)
        self.norm_k = nn.RMSNorm(d_model)

    def forward(self, token_ids: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        prev_ids = torch.nn.functional.pad(token_ids[:, :-1], (1, 0), value=0)
        idx = ((prev_ids * self.prime) ^ token_ids).remainder(self.table_size)
        e = self.table(idx)
        gate = torch.sigmoid((self.norm_h(h) * self.norm_k(self.w_k(e))).sum(dim=-1, keepdim=True) / (h.size(-1) ** 0.5))
        return h + gate * self.w_v(e)
```

## Hyperparameter Knobs & Safe Defaults

- **Sparsity allocation (U-shaped scaling law):** Allocate roughly **20%–25%** of total sparse parameter budget to Engram memory tables and **75%–80%** to MoE experts; over-allocating to memory starves dynamic reasoning capacity.
- **Layer placement:** Inject Engram into a few **early-to-mid layers** (e.g., layers 2 and 15 in DeepSeek's 27B setup)—placing it only at layer 0 lacks context for gating, while placing it in every layer wastes lookup bandwidth.
- **Sparse optimizer updates:** Update only the rows touched in each batch (`sparse` Adam / row-wise sharded embedding optimizer with `wd = 0`) so optimizer step cost stays `O(B*S)` rather than `O(table_size)`.

## 100-Step Smoke Test

- Verify **zero-init** on `table` or `w_v` so step-0 loss matches baseline identically, confirm hash indices have low collision skew across a 1M-token sample, and verify optimizer step time does not scale with total table rows (catches dense AdamW accidentally sweeping 100M untouched rows!).

## Tradeoffs, Failure Modes & Scale Behavior

- Increases total parameter count on disk/DRAM dramatically while keeping active FLOPs nearly flat; requires model-parallel embedding sharding (`All-to-All` table lookup) during training and async host-DRAM prefetch during serving.
- Because `modded-nanogpt` proved massive hashed tables can shave huge time off short validation loss benchmarks, always evaluate **reasoning and generalization benchmarks** alongside perplexity to confirm tables aren't merely overfitting n-gram statistics.
