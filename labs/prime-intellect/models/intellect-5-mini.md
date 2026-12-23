---
id: intellect-5-mini
lab: prime-intellect
kind: model
title: INTELLECT-5-mini — Pre-training from Scratch and Measuring Code Loss
year: 2026
last_verified: "2026-12-23"
summary: Prime Intellect trained an 87B model with 3.6B active parameters per token on 5.5T tokens. Its checkpoint series supports two separate analyses, screening for memorization and measuring compute to reach a target loss.
techniques:
  - autonomous-operator-and-research-agents
  - bpb-and-scaling-ladder-evals
  - contamination-filtered-checkpoint-perplexity-eval
sources:
  - title: "INTELLECT-5-mini: Automating Pretraining Research"
    url: https://www.primeintellect.ai/blog/pretraining-intellect-5-mini
    kind: blog
  - title: "UncheatableEval-2026-10"
    url: https://huggingface.co/datasets/Jellyfish042/UncheatableEval-2026-10
    kind: docs
---

## Architecture & Training Run

Prime Intellect announced INTELLECT-5-mini on **December 22, 2026**. After post-training a DeepSeek base for INTELLECT-4, the team trained this model from scratch.

| Quantity | Reported value |
| --- | --- |
| Parameters | 87B total, 3.6B active per token |
| Training budget | 5.5T tokens, about 1,528 tokens per active parameter (TPP) |
| Hardware and elapsed time | 1,024 H100s for 5.5 days |
| Learning rate | Decay from 4.4T to 5.5T tokens |
| Operations | 91.6% goodput, zero human infrastructure interventions |

Three pre-training researchers designed experiments with agents across model sizes and training budgets. Agents tuned baselines, investigated surprises and wrote and optimized most of the custom GPU kernels. An operator agent monitored GPUs and training metrics throughout the run and coordinated recovery and evaluations. The aggregate goodput includes the whole system. No controlled comparison isolates the contribution of any agent.

## What the Public Loss Measures

Prime scored **82 checkpoints** against UncheatableEval-2026-10. The original test split contains 7,500 documents across 15 domains. Recent publication alone could not exclude older passages. Prime searched for exact and partial training matches, then also excluded documents whose loss fell at least 5% relative to the typical change in their category between any two consecutive checkpoints.

The resulting common set contained **5,525 documents**, including **894 of 2,000 code files**. Prime scored all 28 base models on that set. The screen uses INTELLECT-5-mini's trajectory and can remove material it predicts particularly well. It cannot rule out exposure by other models. At 5.5T tokens, Prime reports **0.5540 bits per byte overall** and **0.3485 bits per byte on code**. Scores on the full dataset have a different denominator.

## Compute to Match Code Loss

Prime estimates training cost with $6 N_{\mathrm{active}} T$ for $T$ training tokens. The multiplier divides the reference budget by the cost for INTELLECT-5-mini to reach the reference loss. The Code view gives two answers.

| Target on filtered code | Scaling prediction | First observed EMA match |
| --- | ---: | ---: |
| Marin Mochi | 32.9× | 38.5× |
| DeepSeek-V4 Pro | 82.9× | 88.1× |

The prediction fits **unaveraged** endpoints of smaller runs and anchors the curve at the final raw mini checkpoint. The observed comparison uses the first sampled **exponential moving average** checkpoint at or below the target. For Marin Mochi that was **3.02T tokens**, or **2.6%** of Mochi's estimated compute. A crossing between evaluations could have occurred earlier. Neither column measures hardware speedup or isolates the effect of EMA.

- **Budget sensitivity.** Prime uses lower bounds for some partial disclosures and assumes about 1,528 TPP when counts are unknown. Underestimating reference FLOPs reduces both ratios. Conversely, diminishing returns for a longer-trained reference can exaggerate apparent recipe gains. Equalizing TPP changes the accounting while holding measured loss fixed.
- **Evaluation sensitivity.** Domain mix, document formatting, context and scored byte boundaries can change rankings. Post-training can raise perplexity. Prime compared base checkpoints only and did not approximate missing bases by fine-tuning post-trained models on pre-training-style text.

## Internal Code Evaluation

Prime weighted two tasks equally, predicting whole private files and predicting recent public edits given surrounding code. In a **separate temporal study** it compared early 2025 and late 2026 commits from the same 17 repositories. Every model had higher loss on the newer code. INTELLECT-5-mini and Inkling 2 Mini saw smaller increases than peers on average. Older code may have circulated more widely, newer APIs favor recent training data, and the later code was less repetitive. Holding repositories fixed cannot distinguish these explanations.

## Disclosure Boundaries

The active/total split is consistent with sparse computation. The announcement does not explicitly identify an MoE topology or specify expert counts, routing, attention, optimizer, data proportions, precision, EMA profile or kernel names. Prime plans a technical report on the architecture, recipe and ablations. The cited announcement does not confirm a 2027 release date for the report or weights.
