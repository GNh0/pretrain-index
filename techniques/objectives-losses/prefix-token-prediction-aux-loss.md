---
id: prefix-token-prediction-aux-loss
name: "Prefix Token Prediction (PTP) Auxiliary Loss"
category: objectives-losses
modalities:
  - text
era: 2026
summary: "Adds a lightweight auxiliary cross-entropy head trained to predict the longest byte-prefix subtoken of the current target token, delivering denser sub-token compositional gradients that stack additively with Multi-Token Prediction (MTP) at negligible overhead."
optimizes:
  - sample-efficiency
  - compute-efficiency
evidence_tier: T2_single_ablation
aliases:
  - PTP
  - Prefix Token Prediction
  - Subtoken Prefix Auxiliary Loss
secondary_categories:
  - tokenization
scale_regimes:
  - tiny-speedrun
  - small-mid
scaling_verdict: untested-at-scale
trades_off:
  - systems-throughput
step_overhead: moderate
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
edges:
  requires:
    - bpe-and-vocab-scaling
  synergizes_with:
    - multi-token-prediction
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "modded-nanogpt PR #337 (Record #88, 2026)"
    date: "2026-06"
    scale:
      params_total: "124M GPT-2 speedrun scale"
      precision: "bf16"
    outcome: positive
    metric: "steps_and_time_to_target_val_loss"
    delta: "-15 steps, -0.78s wall-clock (val loss 3.27782 vs 3.28091 at 1375 steps, p = 0.00029)"
    notes: "Key finding: PTP stacked additively WITH Multi-Token Prediction (MTP); replacing MTP with PTP performed worse than keeping both."
    source_url: "https://github.com/KellerJordan/modded-nanogpt/pull/337"
    locator: "PR #337 description & ablation logs"
assumptions:
  relies_on:
    - "Subword BPE/Unigram vocabulary contains byte-prefix tokens sharing leading bytes with multi-byte target tokens."
    - "Static offline lookup table `prefix_id[tok]` is built once from the tokenizer vocabulary."
  why_it_stalled: "Discovered in 2026 speedrun research (`modded-nanogpt` PR #337); not yet tested in large 7B-100B+ frontier pretraining runs where full vocab LM-head projections are expensive."
sources:
  - title: "modded-nanogpt PR #337 — Prefix Token Prediction (PTP)"
    url: "https://github.com/KellerJordan/modded-nanogpt/pull/337"
    kind: pull_request
---

## Problem & Motivation

Standard BPE next-token cross-entropy treats every token ID as an opaque categorical class. Predicting `"running"` when the target is `"runner"` gets the **exact same infinite-distance penalty** as predicting `"banana"`, wasting morphological and byte-level compositional structure embedded in the vocabulary. Meanwhile, Multi-Token Prediction (`multi-token-prediction`) densifies gradients along the *horizontal* (future-time) axis (`t+2, t+3`), but leaves the *internal sub-token structure* of `t+1` untouched.

**Prefix Token Prediction (PTP)** gives the backbone dense hierarchical supervision on `t+1` itself: alongside predicting the exact target token $x_{t+1}$, an auxiliary term predicts the **longest proper byte-prefix token** $p(x_{t+1}) \in V$ contained in the tokenizer vocabulary (e.g., `"inter"` for `"international"`).

## Mechanism & Clean-Room Architecture

1. **Offline vocabulary mapping (one-time, zero runtime cost):** For every token $v \in \{0, \dots, V-1\}$ with byte sequence $b(v)$:
   - Search strictly shorter proper prefixes $b(v)[:\ell]$ for $\ell = |b(v)| - 1, \dots, 1$.
   - Set `prefix_table[v]` to the token ID of the longest prefix present in the tokenizer vocabulary (or `ignore_index = -100` for single-byte tokens with no proper prefix).
2. **Training loss:** Either reuse the main LM head logits via a learned small residual adapter / shifted projection, or compute a weighted auxiliary cross-entropy term targeting `prefix_table[targets]`. Discard auxiliary projection parameters at inference (zero serving cost).

```python
import torch
import torch.nn.functional as F

def build_bpe_prefix_table(token_bytes_list: list[bytes], ignore_index: int = -100) -> torch.Tensor:
    """Maps each vocab token ID to the ID of its longest proper byte-prefix token in vocab."""
    bytes_to_id: dict[bytes, int] = {}
    for tid, raw in enumerate(token_bytes_list):
        if raw and raw not in bytes_to_id:
            bytes_to_id[raw] = tid

    table = torch.full((len(token_bytes_list),), ignore_index, dtype=torch.long)
    for tid, raw in enumerate(token_bytes_list):
        for cut in range(len(raw) - 1, 0, -1):
            pref = raw[:cut]
            if pref in bytes_to_id:
                table[tid] = bytes_to_id[pref]
                break
    return table

def ptp_auxiliary_loss(
    hidden: torch.Tensor,          # [N, D] final hidden states
    targets: torch.Tensor,         # [N] target token IDs
    ptp_head,                      # Linear(D, V) or shared LM head with projection adapter
    prefix_table: torch.Tensor,    # [V] long lookup table on device
    ptp_weight: float = 0.25,
    ignore_index: int = -100,
):
    pref_targets = prefix_table[targets]
    if (pref_targets == ignore_index).all():
        return hidden.new_zeros(())
    logits = ptp_head(hidden).float()
    return ptp_weight * F.cross_entropy(logits, pref_targets, ignore_index=ignore_index)
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Do NOT replace MTP with PTP:** In `modded-nanogpt` PR #337, substituting PTP for MTP regressed compared to keeping both — they capture orthogonal axes (sub-token hierarchy vs. future horizon).
- **LM-head FLOP & HBM cost at large `V`:** Running a second full `[N, V]` matmul + softmax doubles LM-head memory/FLOPs if `V = 128K–256K`. Mitigate by using a lightweight adapter + shared `lm_head` fused into chunked CE, or running PTP only on a subsampled fraction of positions / early stages.
- **Byte vs. string prefixes:** Always operate on raw **UTF-8 bytes** (`raw[:cut]`), not decoded Unicode codepoints — multi-byte UTF-8 characters and GPT-2 byte-level BPE spaces (`Ġ`) otherwise fail silently or produce invalid prefixes.
- **Single-byte / special tokens:** Special tokens (`<bos>`, `<eos>`) and 1-byte ASCII characters have no proper prefix; ensure they map to `ignore_index=-100` so they never dilute loss or collide with real byte tokens.

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `ptp_weight` | `0.1 – 0.3` (or decayed over training) | `0.05 – 0.5` | Keep smaller than main CE (`1.0`); tune alongside `mtp_weight` when stacked. |
| `head_design` | Separate small adapter + tied/shared `lm_head` | Tied vs. untied linear | Untied `Linear(D, V)` avoids logit interference between exact token and prefix prediction. |
| `decay_schedule` | Constant or cosine-decaying aux weight | Constant / linear decay | Decaying near cooldown ensures final logits optimize pure next-token CE. |

## 100-Step Smoke Test

1. Spot-check 20 random multi-character tokens from `prefix_table`: verify every decoded `(token, prefix)` pair satisfies `token_bytes.startswith(prefix_bytes)` and `len(prefix_bytes) < len(token_bytes)`.
2. Check coverage fraction `(prefix_table[targets] != -100).float().mean()` on a real batch (expect typically `~50%–85%` depending on vocab size).
3. Verify zero interference with inference: deleting the PTP head/adapter after step 100 must yield bit-identical forward logits.

## When NOT to Use

- Do **not** use with character-level or byte-level tokenizers (`byte-latent-and-dynamic-patching`) where tokens have no meaningful sub-token prefix hierarchy.
- Exercise caution on massive vocabularies (`V >= 128K`) unless you confirm the extra LM-head backward FLOPs stay smaller than the step-count reduction via a controlled iso-time run.
