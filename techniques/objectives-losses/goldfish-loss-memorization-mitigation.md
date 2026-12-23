---
id: goldfish-loss-memorization-mitigation
name: "Goldfish Loss (Deterministic Token-Drop Memorization Mitigation)"
category: objectives-losses
modalities:
  - text
  - multimodal
era: 2024
summary: "Excludes a deterministically hashed subset of tokens from the next-token cross-entropy loss so the model never memorizes exact verbatim sequences across epochs or duplicates, cutting extractable memorization sharply while preserving downstream utility (adopted at 8B/70B production scale in Apertus)."
optimizes:
  - downstream-inference
  - stability
evidence_tier: T1_replicated_ablation
aliases:
  - Goldfish Objective
  - Token-Dropped Loss
  - Memorization-Mitigating Loss
secondary_categories:
  - data-curation
scale_regimes:
  - small-mid
  - large
scaling_verdict: scales-up
trades_off:
  - sample-efficiency
step_overhead: low
blast_radius: local-module
symptoms_addressed:
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - token-sum-gradient-accumulation-fix
    - benchmark-decontamination-and-canary-probes
    - minhash-and-exact-deduplication
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Be like a Goldfish, Don't Memorize! (Hans et al., NeurIPS 2024)"
    date: "2024-06"
    scale:
      params_total: "1B-7B (Llama-2 architecture continued & from-scratch)"
      precision: "bf16"
    outcome: positive
    metric: "verbatim_extractable_memorization_and_benchmarks"
    delta: "Drastically reduced verbatim training-data extraction/regurgitation while preserving downstream language modeling and reasoning performance using deterministic context-hashed token masking"
    notes: "Hashing the preceding `h` tokens ensures the exact same token is dropped every time the duplicate sequence appears across epochs or near-duplicate web copies."
    source_url: "https://arxiv.org/abs/2406.10209"
    locator: "Abstract, Section 3-5"
  - source_label: "Apertus: Democratizing Open and Compliant LLMs (2025)"
    date: "2025-09"
    scale:
      params_total: "8B & 70B"
      precision: "bf16"
    outcome: positive
    metric: "memorization_compliance_and_downstream_eval"
    delta: "Production-adopted Goldfish loss across 8B and 70B compliant multilingual pretraining runs to suppress verbatim memorization of training data while retaining competitive global benchmark quality"
    notes: "Combined with strict copyright/robots.txt filtering and open multilingual data pipelines."
    source_url: "https://arxiv.org/abs/2509.14233"
    locator: "Abstract & Pretraining Objective section"
assumptions:
  relies_on:
    - "A small fraction (`1/k`, e.g. 2%-25%) of tokens being excluded from loss prevents exact verbatim sequence chaining without degrading general syntax/reasoning."
    - "Hash window `h` is wide enough to match duplicate passages reliably while short enough to handle slight prefixes."
  why_it_stalled: "Mainly adopted in compliance-focused and open-weight deployments (e.g., Apertus) because dropping `1/k` tokens slightly increases tokens-needed for identical raw perplexity (a deliberate privacy/copyright tradeoff)."
sources:
  - title: "Be like a Goldfish, Don't Memorize! Mitigating Memorization in Generative LLMs"
    url: "https://arxiv.org/abs/2406.10209"
    kind: paper
  - title: "Apertus: Democratizing Open and Compliant LLMs for Global Language Environments"
    url: "https://arxiv.org/abs/2509.14233"
    kind: paper
---

## Problem & Motivation

Generative LLMs memorize verbatim spans of training text — personal data, API keys, book passages, and song lyrics — especially when sequences appear repeatedly via web duplication or multi-epoch pretraining. Even strong deduplication (`minhash-and-exact-deduplication`) misses fuzzy copies and multi-epoch repetition. Post-hoc unlearning or inference output filters are brittle and easy to jailbreak.

**Goldfish Loss** stops verbatim memorization *at the objective level*: by excluding a deterministically selected subset of tokens from the cross-entropy loss (while keeping them visible in the forward input context!), the model is forced to "forget" exact verbatim transitions and rely on generalizable language understanding whenever generating long passages.

## Mechanism & Clean-Room Architecture

Why **deterministic hashing** instead of random token dropout? With naive i.i.d. random dropout, a duplicate sequence seen `E` times will eventually have *every* token supervised on at least one pass, allowing full verbatim memorization!

Instead, Goldfish Loss uses a hash function $H$ over the preceding $h$ context tokens `x[t-h : t]` to decide whether position $t$ is dropped from the loss:

$$
m_t = \mathbb{I}\!\left[ H\big(x_{t-h}, \dots, x_{t-1}\big) \bmod k \neq 0 \right]
$$

- When $m_t = 0$ (roughly `1/k` of tokens), token $t$ still sits in the causal attention context so the forward pass stays intact, **but receives zero CE loss gradient**.
- Whenever the exact same context appears again (multi-epoch or duplicate document), the **exact same token** $t$ is masked again — breaking the verbatim memorization chain permanently.
- The loss is computed using exact active-token normalization (`token-sum-gradient-accumulation-fix`).

```python
import torch
import torch.nn.functional as F

def goldfish_loss(
    logits: torch.Tensor,          # [B, L, V] predicting targets = input_ids[:, 1:]
    input_ids: torch.Tensor,       # [B, L+1] full context including targets
    drop_k: int = 4,               # drop ~1/k tokens deterministically (e.g., k=4 -> 25%, k=50 -> 2%)
    hash_width: int = 13,          # preceding token window h
    ignore_index: int = -100,
):
    B, L = logits.shape[:2]
    targets = input_ids[:, 1:L+1]  # [B, L]
    device = input_ids.device

    # Deterministic lightweight rolling/dot-product hash over preceding h tokens
    # Pad left with zeros so early positions have a full window
    padded = F.pad(input_ids[:, :L], (hash_width - 1, 0), value=0)
    windows = padded.unfold(dimension=1, size=hash_width, step=1).to(torch.int64)  # [B, L, h]
    primes = torch.tensor(
        [1000003 + 97 * i for i in range(hash_width)], dtype=torch.int64, device=device
    )
    # Use unsigned-like modular arithmetic (avoid negative modulo quirks)
    raw_hash = (windows * primes.view(1, 1, hash_width)).sum(dim=-1)
    # Additional splitmix-style avalanche step to prevent correlation on similar prefixes
    h = (raw_hash ^ (raw_hash >> 17)) * 2654435761
    drop_mask = (h & 0x7FFFFFFF) % drop_k == 0  # [B, L] True -> excluded from loss

    masked_targets = targets.masked_fill(drop_mask, ignore_index)
    # Use exact sum/active_count (pair with global token-sum grad accum across microbatches)
    active = (masked_targets != ignore_index).sum().clamp_min(1)
    loss_sum = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(),
        masked_targets.reshape(-1),
        ignore_index=ignore_index,
        reduction="sum",
    )
    return loss_sum / active
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Random masking fails completely:** Replacing the deterministic context hash with `torch.rand() < 1/k` lets duplicates/multi-epoch runs memorize 100% of tokens across passes. Always hash the local context window `x[t-h:t]`.
- **Linear hash correlation / modulo bias:** A naive sum of raw token IDs can correlate with adjacent tokens. Always pass the context window through a mixing step (e.g., prime-weighted multiply-xor or Murmur/SplitMix/table hash) so dropped indices distribute uniformly across text.
- **Masking target counts inside gradient accumulation:** Because `drop_mask` varies slightly across micro-batches, pair Goldfish Loss with `token-sum-gradient-accumulation-fix` (`reduction="sum"` divided by global active tokens) so micro-batches aren't silently misweighted.
- **Exact drop rate (`k`) vs. capability tradeoff:** Original Hans et al. tested aggressive values like `k=4` (25% dropped — strongest verbatim suppression); large production runs like Apertus tune `k` carefully to balance memorization risk against token efficiency on code/math/rare facts.
- **Never skip validation loss on unmasked tokens:** Evaluate held-out perplexity on **100% unmasked tokens** so validation remains comparable to non-Goldfish baselines.
- **Short sequences & prompt boundaries:** Keep `hash_width` modest (e.g., `13`–`50`) — if `h` exceeds typical repeated phrases or starts across document boundaries without resetting, the same phrase placed after different headers will get different hashes and leak verbatim! (Using `h = 13` balances locality against prefix collisions.)

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `drop_k` (`k`) | `4` (strict anti-memorization) or `50` (mild compliant pretraining) | `3 – 50` | Drops `1/k` of target tokens; lower `k` suppresses shorter verbatim quotes but costs more tokens to reach equal PPL. |
| `hash_width` (`h`) | `13` | `4 – 50` | Smaller `h` stays robust across shifted prefixes; larger `h` gives slightly cleaner statistical independence. |
| `mask_static_vs_dynamic` | Deterministic hash (`static` per context) | Always deterministic | Essential invariant — never randomize across epochs. |
| `stage_application` | Full pretraining (Apertus) or late/repeat epochs | Stage 1+ | Especially high ROI in multi-epoch / continued pretraining where memorization spikes. |

## 100-Step Smoke Test

1. Feed the same sequence twice with a shifted unrelated prefix (`len > hash_width`): assert the **exact same token positions** are dropped in the suffix (`drop_mask` identical after offset `hash_width`).
2. Verify empirical drop fraction `drop_mask.float().mean()` lies tightly around `1.0 / drop_k` (`±0.02`).
3. Confirm training loss decreases normally and no NaN/division-by-zero occurs even on short micro-batches.

## When NOT to Use

- Do **not** apply aggressive Goldfish masking (`k=2..4`) during short coding/exact-syntax SFT or structured tool-call formatting runs where exact verbatim reproduction of API schemas, imports, or boilerplate is explicitly desired.
- Avoid on strictly single-epoch, heavily deduplicated runs if your deployment does **not** require verbatim copyright/privacy memorization guarantees and every token of compute counts toward raw perplexity.
