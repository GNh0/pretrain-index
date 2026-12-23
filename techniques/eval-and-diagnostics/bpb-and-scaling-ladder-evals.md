---
id: bpb-and-scaling-ladder-evals
name: Tokenizer-Invariant Bits-Per-Byte (BPB) & Continuous Early-Signal Scaling Ladders (OLMES / CORE)
category: eval-and-diagnostics
modalities:
  - modality-agnostic
era: 2024
summary: "Evaluates pre-training progress using tokenizer-invariant Bits-Per-Byte (BPB) plus continuous likelihood/margin metrics on curated early-signal benchmark suites (OLMES / FineTasks / DCLM CORE) so 150M-1B proxy experiments cleanly predict 70B downstream rankings."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - downstream-inference
evidence_tier: T1_replicated_ablation
aliases:
  - Bits-Per-Byte
  - BPB
  - OLMES
  - DCLM CORE
  - Scaling Ladder Evals
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: config-only
symptoms_addressed:
  - val-downstream-mismatch
  - hp-transfer-failure
edges:
  requires: []
  synergizes_with:
    - contamination-filtered-checkpoint-perplexity-eval
    - autonomous-operator-and-research-agents
    - bpe-and-vocab-scaling
    - chinchilla-isoflop-scaling
    - model-based-quality-filtering
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "OLMES: A Standard for Language Model Evaluations (Gu et al., AllenAI, NAACL 2025)"
    date: "2024-06"
    scale:
      params_total: "150M -> 70B base models"
      precision: "bf16"
    outcome: positive
    metric: "small_to_large_rank_correlation"
    delta: "Standardized cloze-formulation (CF) vs multiple-choice (MCF) prompts and length-normalized log-likelihoods, giving smooth, low-variance signals down to 1B models where naive MCQ accuracy stays flat at random chance"
    notes: "Showed small changes in prompt formatting, choice normalization, or answer phrasing can swing base-model rankings by >10 points!"
    source_url: "https://doi.org/10.18653/v1/2025.findings-naacl.282"
    locator: "Section 3-5, Table 1-3"
  - source_label: "DataComp-LM CORE & FineWeb Early-Signal Tasks (Li et al. / Penedo et al., NeurIPS 2024)"
    date: "2024-06"
    scale:
      params_total: "400M -> 7B data ablation ladders"
      precision: "bf16"
    outcome: positive
    metric: "signal_to_noise_ratio"
    delta: "Centering 22 tasks relative to random-chance baseline (CORE) and tracking continuous answer BPB yielded smooth monotonic curves at 400M-1.7B that correlated tightly with 7B+ MMLU/reasoning"
    notes: "Filtering out noisy high-variance benchmarks (where seed noise exceeds real method deltas) prevented false positives across hundreds of data ablations."
    source_url: "https://doi.org/10.52202/079017-0455"
    locator: "Section 2.3, Table 1"
  - source_label: "INTELLECT-5-mini: Automating Pretraining Research"
    date: "2026-12"
    scale:
      params_total: "87B"
      params_active: "3.6B"
      tokens: "5.5T"
      hardware: "1,024 H100s (training)"
    outcome: neutral
    metric: "bits_per_byte"
    delta: "0.5540 overall and 0.3485 on code on the filtered UncheatableEval-2026-10 set."
    notes: "Final measured loss. The multidimensional ladder varied size and budget, with smaller raw endpoints anchored to this run for compute predictions. No proxy sizes reported."
    source_url: https://www.primeintellect.ai/blog/pretraining-intellect-5-mini
    locator: "At the Pareto frontier of pretraining efficiency, opening results and More details on compute multipliers and estimation"
sources:
  - title: "INTELLECT-5-mini: Automating Pretraining Research"
    url: https://www.primeintellect.ai/blog/pretraining-intellect-5-mini
    kind: blog
  - title: "OLMES: A Standard for Language Model Evaluations"
    url: "https://doi.org/10.18653/v1/2025.findings-naacl.282"
    kind: paper
  - title: "DataComp-LM: In search of the next generation of training sets for language models"
    url: "https://doi.org/10.52202/079017-0455"
    kind: paper
  - title: "The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale"
    url: "https://doi.org/10.52202/079017-0970"
    kind: paper
---

## Mechanism

Two classic evaluation traps ruin autonomous hill-climbing and research ablations:
1. **Tokenizer Apples-to-Oranges Trap:** Comparing per-token cross-entropy `L_tok` across two runs with different tokenizers (e.g., 50K vs 128K BPE or `byte-latent-and-dynamic-patching`) is mathematically invalid. Always normalize to **Bits-Per-Byte (BPB)**:
   ```
   BPB = (total_nll_nats / ln(2)) / total_utf8_bytes
   ```
2. **Emergent Step-Function Blindness at Small Scale:** Discrete accuracy on MMLU or GSM8K sits flat near random chance (`25%` or `0%`) at `150M–1B`, hiding whether a new optimizer or data mix is actually winning! Measuring **continuous Bits-Per-Byte on the correct completion tokens** (plus OLMES cloze-formulation log-likelihood margin `log P(correct) - max log P(wrong)`) reveals smooth, monotonic, low-variance scaling laws even at `150M` parameters!

## Minimal Clean-Room Pseudocode

```python
import math

def compute_bpb(total_nll_nats: float, total_utf8_bytes: int) -> float:
    # Exact tokenizer-invariant metric across BPE-32K, BPE-128K, Unigram, and raw byte models
    return (total_nll_nats / math.log(2.0)) / max(1, total_utf8_bytes)
```

## Hyperparameter Knobs & Safe Defaults

- **Always run multi-domain held-out BPB:** Track at least 5 clean, decontaminated validation slices (`general_web`, `code`, `math`, `academic/books`, `long_context`)—never hill-climb on a single web validation shard (like raw C4) alone, because `model-based-quality-filtering` can raise raw C4 BPB while massively improving every real capability!
- **Seed variance baseline:** Run 2–3 random seeds on your baseline once to measure the exact noise floor (`±σ`); refuse to claim a "win" unless `|Δ| > 2σ`!

## 100-Step Smoke Test

- Verify your BPB computation sums raw token NLL over the exact UTF-8 byte length of the evaluated text (excluding `<BOS>`/`<PAD>` special tokens from byte counts) and confirm two identical models with different batch sizes produce the exact same BPB to 4 decimal places.

## Tradeoffs, Failure Modes & Scale Behavior

- Continuous likelihood/BPB correlates tightly with downstream accuracy within an architecture family, but always pair with **actual greedy/pass@k generation evals** on code/math once models pass `~1B–3B` so subtle repetition or formatting bugs don't slip past likelihood-only checks.
