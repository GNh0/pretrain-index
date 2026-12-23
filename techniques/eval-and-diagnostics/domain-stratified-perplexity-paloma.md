---
id: domain-stratified-perplexity-paloma
name: "Domain-Stratified Multi-Source Perplexity Tracking (Paloma)"
category: eval-and-diagnostics
modalities:
  - text
era: 2023
summary: "Evaluates pre-training checkpoints across 500+ fine-grained language, code, forum, academic, and dialect sub-domains (Paloma) instead of a single aggregate validation corpus (WikiText/C4), exposing silent domain regressions caused by aggressive filtering, deduplication, or upsampling mixes."
optimizes:
  - sample-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - Paloma
  - Stratified Perplexity
  - Multi-Domain Val Loss
  - Fine-Grained Fit Eval
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: data-pipeline
symptoms_addressed:
  - val-downstream-mismatch
  - late-stage-plateau
edges:
  requires: []
  synergizes_with:
    - contamination-filtered-checkpoint-perplexity-eval
    - bpb-and-scaling-ladder-evals
    - midrun-branching-annealing-ab-eval
    - automated-domain-mixing-doremi-regmix
    - benchmark-decontamination-and-canary-probes
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Paloma (Magnusson et al., AI2, 2023 / ICML 2024)"
    date: "2023-12"
    scale:
      params_total: "Evaluated across dozens of open 70M-70B LLMs (Pythia, OLMo, Llama, etc.)"
      precision: "bf16/fp16"
    outcome: positive
    metric: "domain_coverage_and_regression_detection"
    delta: "Stratified held-out perplexity across 585 distinct text and code sub-domains from 18 sources, uncovering sharp domain-specific regressions (e.g., code, dialects, academic papers) completely masked by single aggregate corpora like C4 or WikiText"
    notes: "Recommends pairing raw NLL with tokenizer-invariant bits-per-byte (BPB) and explicit decontamination checks."
    source_url: "https://arxiv.org/abs/2312.10523"
    locator: "Section 2-4, Table 1-3"
assumptions:
  relies_on:
    - "Clean decontamination of pre-training web scrapes against all evaluated Paloma slices"
    - "Reporting tokenizer-invariant bits-per-byte (BPB) whenever comparing models with different vocabularies"
    - "Balanced weighting/reporting (macro-average across domains, NOT token-weighted micro-average dominated by large slices)"
  why_it_stalled: "Evaluating all 585 slices at high frequency slows training if run on huge token counts per slice, and stale 2023 slices can leak into newer web scrapes (CommonCrawl/FineWeb) without strict substring/n-gram decontamination."
sources:
  - title: "Paloma: A Benchmark for Evaluating Language Model Fit"
    url: "https://arxiv.org/abs/2312.10523"
    kind: paper
---

## Problem & Motivation

Tracking a single aggregate validation loss (like FineWeb val, C4 val, or WikiText-103) routinely **lies by omission**. Suppose your new heuristic filter boosts clean English news by `0.03` BPB while silently wiping out **Rust code, LaTeX math, StackExchange Q&A, legal contracts, or African American English / regional dialects**—your aggregate validation curve drops *lower*, celebrating a regression that cripples real-world capabilities!

**Paloma** replaces the single val-loss scalar with a **high-resolution diagnostic radar** across **585+ fine-grained language and code sub-domains**.

## Mechanism & Clean-Room Architecture

1. **Hierarchical Domain Stratification:** Instead of dumping held-out documents into one flat `.bin` file, organize eval documents into fine-grained slices `(source, sub_domain)` across:
   - Web & communities (distinct subreddits, forums, blogs, news outlets).
   - Code (stratified *per programming language*: Python, C++, Rust, JS, SQL, Shell, HTML).
   - Academic & technical (arXiv subjects, math, biomedical/PubMed, legal).
   - Linguistic diversity (regional dialects, informal speech, non-standard syntax).
2. **Per-Domain BPB Scoring (Not Raw Perplexity!):** For every slice `d`, accumulate exact total cross-entropy nats `sum_nll[d]` and exact raw UTF-8 byte count `total_bytes[d]` (ignoring BOS/padding tokens). Compute:
   `BPB[d] = sum_nll[d] / (ln(2) * total_bytes[d])`.
   Now scores remain **100% comparable across different tokenizers, vocab sizes, and BPE merges**.
3. **Macro-Average + Worst-Slice Regression Diffs:** When comparing Run B vs Baseline A, never stare only at the grand mean! Inspect:
   - **Macro-mean BPB** across sources (prevents one giant Wikipedia slice from drowning out code/math).
   - **Top-10 improved and Top-10 *regressed* sub-domains** (`ΔBPB = BPB_B[d] - BPB_A[d]`).

```python
import math
import torch
import torch.nn.functional as F

@torch.no_grad()
def eval_stratified_bpb(model, domain_batches: dict[str, list[tuple[torch.Tensor, torch.Tensor, int]]]):
    """Evaluate exact UTF-8 bits-per-byte (BPB) independently per fine-grained domain slice.
    Each item in domain_batches[domain] is (input_ids, target_ids, num_utf8_bytes).
    """
    model.eval()
    results = {}
    for domain, batches in domain_batches.items():
        total_nats = 0.0
        total_bytes = 0
        for x, y, n_bytes in batches:
            logits = model(x).float()
            # Sum exact token NLL (ignore padding = -100)
            loss_sum = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1),
                                       ignore_index=-100, reduction="sum")
            total_nats += loss_sum.item()
            total_bytes += n_bytes
        results[domain] = total_nats / (math.log(2.0) * max(1, total_bytes))

    macro_bpb = sum(results.values()) / max(1, len(results))
    return {"macro_bpb": macro_bpb, "per_domain_bpb": results}

def top_domain_regressions(base_bpb: dict[str, float], cand_bpb: dict[str, float], k: int = 10):
    deltas = [(d, cand_bpb[d] - base_bpb[d]) for d in base_bpb if d in cand_bpb]
    deltas.sort(key=lambda pair: pair[1], reverse=True)  # positive = worse BPB (regression!)
    return deltas[:k]
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Perplexity Is Invalid Across Tokenizers:** Comparing raw `exp(CE)` of a 32K-vocab Llama-2 model against a 128K-vocab Llama-3 model is mathematically meaningless (bigger vocabs artificially shift per-token NLL upward while lowering token count!). Always store `utf8_bytes` alongside every eval slice and report **BPB** (`bpb-and-scaling-ladder-evals`).
- **Contamination Silently Corrupts Public Paloma Slices:** Modern web crawls (CommonCrawl / GitHub) can overlap 2023 Paloma sources (especially Reddit/arXiv/GitHub). If Run B accidentally leaks 1% of Paloma slices during filtering changes, BPB drops artificially—always run **n-gram decontamination** (`benchmark-decontamination-and-canary-probes`) and maintain an **internal private fresh-date holdout** (e.g., post-training-cutoff text).
- **Document Boundary / Context Truncation Skew:** Scoring each slice with different sequence packing vs standalone padded sequences shifts average context depth per token—always evaluate baseline and candidate models using the **exact same context packing / sliding-window stride**!
- **Over-Frequent Full-Suite Runs Waste GPUs:** Running all 585 domains every 50 steps slows training badly. Use a **two-tier cadence**: fast 12-source summary (`~1M` tokens total) every `500–1,000` steps + full 585-domain sweep at checkpoint milestones / cooldown branches (`midrun-branching-annealing-ab-eval`).
- **BPB ≠ Instruction/Reasoning Mastery:** Low perplexity on arXiv LaTeX doesn't guarantee zero-shot GSM8K accuracy—pair Paloma with task-level evaluations (OLMES/CORE) on final checkpoints.

## Knobs & Hyperparameters

| Knob | Typical Range | Effect & Tuning Rule |
|---|---|---|
| `fast_tier_domains` | `10 – 20` representative slices | Cheap inline telemetry run every `500–1,000` steps (<1% overhead). |
| `full_tier_cadence` | Every `5K – 20K` steps + branches | Complete 500+ slice sweep catching subtle long-tail regressions. |
| `report_metric` | `BPB` (primary) + `NLL` | Guarantees apples-to-apples comparisons across tokenizer experiments. |
| `eval_precision` | `fp32` logits / `bf16` backbone | Matches validation CE standard and avoids rare-token BF16 `logsumexp` noise. |
| `sliding_window_stride` | Fixed (e.g., `S` non-overlapping or `S/2`) | Keep identical across all compared runs to prevent context-depth bias. |

## 100-Step Smoke Test

1. Run `eval_stratified_bpb` on a random-init model (`vocab = V`): verify every slice outputs `BPB ≈ log2(V) / avg_bytes_per_token` (sanity check catching byte-counting bugs immediately!).
2. Verify two identical checkpoints scored under **two different tokenizers** (or byte-packed vs standard packing) confirm clean BPB accounting and identical total `n_bytes`.
3. Deliberately drop code documents from a toy data mix and verify `top_domain_regressions` flags code slices as the #1 regression even if macro web BPB improves!

## When NOT to Use

- Do **not** replace task-level capability benchmarks (math, coding pass@k, instruction following) completely with perplexity—use Paloma as an early *distribution-fit and regression radar*, not the sole release gate.
- Avoid running full 585-slice sweeps on tiny speedrun experiments (`< 500M` params, `< 10B` tokens) where a compact multi-source BPB pack suffices.
