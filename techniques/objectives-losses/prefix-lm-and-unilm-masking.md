---
id: prefix-lm-and-unilm-masking
name: "Prefix-LM & Unified Attention-Mask Pretraining (UniLM & Wang et al.)"
category: objectives-losses
modalities:
  - text
  - multimodal
era: 2019
summary: "Applies bidirectional self-attention over an input prefix and causal masking over the continuation inside a single Transformer stack, enabling unified NLU/NLG training (UniLM) and stronger multitask-prompted generalization than purely causal decoders."
optimizes:
  - downstream-inference
  - sample-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Prefix-LM
  - UniLM
  - Bidirectional Prefix Attention
  - UL2-style Prefix Decoder
secondary_categories:
  - attention-mechanisms
scale_regimes:
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - systems-throughput
step_overhead: high-unless-fused
blast_radius: local-module
symptoms_addressed:
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - flex-attention-and-regional-compile
    - document-packing-intra-doc-masking
    - span-corruption-and-ul2-denoising
  conflicts_with: []
  evolved_from:
    - bidirectional-mlm-pretraining
observations:
  - source_label: "Unified Language Model Pre-training for NLU and NLG (UniLM, Dong et al., 2019)"
    date: "2019-05"
    scale:
      params_total: "340M"
      seq_len: 512
    outcome: positive
    metric: "NLU_and_seq2seq_summarization"
    delta: "Trained a single Transformer jointly with bidirectional, left-to-right, right-to-left, and seq2seq (prefix-LM) attention masks, matching or beating BERT on NLU while outperforming seq2seq baselines on generation"
    notes: "Demonstrated parameter sharing across bidirectional and causal regimes purely via attention mask swaps."
    source_url: "https://arxiv.org/abs/1905.03197"
    locator: "Section 2-3, Table 1-4"
  - source_label: "What Language Model Architecture and Pretraining Objective Work Best for Zero-Shot Generalization? (Wang et al., ICML 2022)"
    date: "2022-04"
    scale:
      params_total: "4.2B (decoder/prefix-LM) vs 6B (enc-dec)"
      tokens: "168B"
    outcome: positive
    metric: "zero_shot_multitask_prompted_eval"
    delta: "Causal decoders led pure unsupervised zero-shot generalization, while Prefix-LM / non-causal encoder-decoder models adapted significantly better after multitask prompted fine-tuning"
    notes: "Controlled comparison isolating architecture (causal vs prefix-LM vs enc-dec) and objective (AR vs MLM/span)."
    source_url: "https://arxiv.org/abs/2204.05832"
    locator: "Section 4-5, Table 1-2, Figure 2"
assumptions:
  relies_on:
    - "Inference queries provide a clearly delimited prompt/prefix whose tokens are processed together in a prefill step."
    - "Attention kernel supports custom block/prefix masks efficiently (e.g., FlexAttention) rather than materializing dense O(L^2) float masks."
  why_it_stalled: "Strict KV-cache reuse across multi-turn chat breaks when prefix boundaries shift dynamically (new user turns cannot retroactively change earlier bidirectional attention states), favoring pure causal masking for frontier chat LLMs — though Prefix-LM remains popular in VLMs (e.g. PaliGemma/Transfusion image prefixes)."
sources:
  - title: "Unified Language Model Pre-training for Natural Language Understanding and Generation (UniLM)"
    url: "https://arxiv.org/abs/1905.03197"
    kind: paper
  - title: "What Language Model Architecture and Pretraining Objective Work Best for Zero-Shot Generalization?"
    url: "https://arxiv.org/abs/2204.05832"
    kind: paper
---

## Problem & Motivation

Purely causal decoder-only LLMs force every token inside a prompt (or input image / document) to attend strictly to earlier prompt tokens, even though the entire prompt arrives simultaneously during prefill. Encoder-decoder models fix this with a separate bidirectional encoder, but double parameter-partitioning complexity and complicate KV-budget allocation between encoder and decoder. **Prefix-LM** gets bidirectional prompt encoding inside a **single homogeneous decoder stack** simply by modifying the attention mask: bidirectional within the prefix `[0, P)` and causal over the target `[P, L)`.

## Mechanism & Clean-Room Architecture

For a sequence of length $L$ split into a prefix $[0, P)$ and a target continuation $[P, L)$:

- Position $q < P$ may attend to all keys $k < P$ (bidirectional).
- Position $q \ge P$ may attend to all keys $k \le q$ (full prefix + causal history).
- Cross-entropy loss is computed **only on target tokens** $q \in [P, L)$ (or optionally on a masked subset inside the prefix as in UniLM).

With **document packing**, add a `doc_id` constraint so attention never leaks across packed documents:

$$
M(q, k) = (\text{doc}_q = \text{doc}_k) \;\land\; \big((q \ge k) \lor (\text{is\_prefix}_q \land \text{is\_prefix}_k)\big)
$$

```python
import torch

def prefix_lm_mask_mod(doc_ids: torch.Tensor, is_prefix: torch.Tensor):
    """Compatible with torch.nn.attention.flex_attention create_block_mask."""
    def mask_mod(b, h, q_idx, kv_idx):
        same_doc = doc_ids[b, q_idx] == doc_ids[b, kv_idx]
        causal = q_idx >= kv_idx
        bidir_prefix = is_prefix[b, q_idx] & is_prefix[b, kv_idx]
        return same_doc & (causal | bidir_prefix)
    return mask_mod

def dense_prefix_lm_mask(seq_len: int, prefix_len: int, device: str = "cuda") -> torch.Tensor:
    """Boolean allowed-attention mask [L, L] (True = attend) for testing/small L."""
    idx = torch.arange(seq_len, device=device)
    q = idx[:, None]
    k = idx[None, :]
    return (q >= k) | ((q < prefix_len) & (k < prefix_len))
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Multi-turn KV-cache invalidation:** In chat/agentic serving, pure causal models append turn 2 directly onto turn 1's KV cache. With Prefix-LM, if you treat turn 1 + turn 2 as bidirectional prefix, turn 1's KV states change and **must be recomputed from scratch** (unless you only apply bidirectional attention to turn-0 static system/image prefixes, as done in PaliGemma / Transfusion).
- **Loss-masking vs. prefix loss:** Because bidirectional prefix tokens can see themselves and future prefix tokens, **never compute next-token CE on prefix tokens** — the model trivially cheats by reading token $t+1$ directly via attention (loss collapses to `0.0` immediately!).
- **Random `prefix_len` sampling:** Always sample $P$ dynamically (e.g., `Uniform[0.1 * L, 0.7 * L]`) during pretraining; fixed $P$ causes position overfitting at the prefix boundary. Note that $P = 0$ recovers pure causal AR.
- **Dense float mask OOM:** Standard FlashAttention-2 only supports causal or sliding masks without extra kernels; materializing a `[B, 1, L, L]` dense mask kills throughput and HBM at `L >= 4096`. Use `FlexAttention` block masks or FlashAttention varlen/prefix extensions.

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `prefix_ratio` (`P/L`) | `Uniform(0.1, 0.6)` (or fixed image prefix for VLMs) | `0.0 – 0.75` | Setting `prefix_ratio=0` on ~20–50% of samples preserves pure causal zero-shot behavior. |
| `loss_on_prefix` | `False` (always mask prefix targets) | `False` | Only enable if simultaneously applying MLM corruption to prefix tokens (UniLM style). |
| `causal_lm_mix_prob` | `0.2 – 0.5` | `0.0 – 0.8` | Adapting a pretrained causal model into Prefix-LM requires a brief cooldown stage (`5–10%` of tokens). |

## 100-Step Smoke Test

1. Verify attention-cheat protection: confirm `loss_targets` masks out **all** prefix tokens `[0, P)` (check `loss` starts near `ln(V)`, never `< 1.0` at step 10).
2. Run a forward pass with a perturbed future token inside `[P, L)` and assert prefix hidden states `[0, P)` are **bit-identical** (`max_abs_diff == 0`), proving no leakage from target into prefix.
3. Perturb a later prefix token `P - 1` and verify earlier prefix state `0` **changes** (`max_abs_diff > 0`), proving bidirectional prefix attention is actually active.

## When NOT to Use

- Do **not** use dynamic text Prefix-LM when serving long multi-turn prefix-cached sessions (prompt caching / RadixAttention relies on causal append-only KV caches).
- Avoid if pure unsupervised zero-shot text completion is your target without downstream multitask/SFT adaptation — Wang et al. (2022) showed standard causal decoders beat Prefix-LM prior to prompted fine-tuning.
