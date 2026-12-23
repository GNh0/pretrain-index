---
id: midrun-branching-annealing-ab-eval
name: "Mid-Run Checkpoint Branching & Cooldown A/B Evaluation Protocol"
category: eval-and-diagnostics
modalities:
  - modality-agnostic
era: 2024
summary: "Forks a live frontier pre-training run from a shared mid-run or pre-annealing checkpoint into parallel short cooldown branches (decaying LR over 50B-200B tokens, as in OLMo 2 Dolmino and Llama 3) to A/B test late-stage data curation, upsampling, or optimization tweaks at real target scale without restarting from step 0."
optimizes:
  - sample-efficiency
  - compute-efficiency
evidence_tier: T3_production_adopted
aliases:
  - Mid-Run Branching
  - Cooldown A/B Eval
  - Annealing Branch Experiments
  - Dolmino Microanneals
  - Shared-Trunk Ablation
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off:
  - compute-efficiency
blast_radius: optimizer-loop
symptoms_addressed:
  - val-downstream-mismatch
  - late-stage-plateau
  - hp-transfer-failure
edges:
  requires:
    - wsd-schedule
  synergizes_with:
    - contamination-filtered-checkpoint-perplexity-eval
    - mid-training-annealing-cooldown
    - bpb-and-scaling-ladder-evals
    - domain-stratified-perplexity-paloma
    - checkpoint-averaging-wsm
  conflicts_with: []
  evolved_from:
    - mid-training-annealing-cooldown
observations:
  - source_label: "2 OLMo 2 Furious (AI2, 2025)"
    date: "2025-01"
    scale:
      params_total: "7B, 13B, 32B dense (microanneals over 50B-100B+ tokens)"
      tokens: "4T-6T main + 50B-300B branches"
      precision: "bf16"
    outcome: positive
    metric: "downstream_eval_signal_and_ablation_cost"
    delta: "Used short 50B-token microannealing branches off a shared trunk checkpoint to rapidly screen Dolmino high-quality data mixes, math/code ratios, and optimizer tweaks directly at target 7B-13B scale before committing full multi-trillion-token cooldowns"
    notes: "Also enabled soup-merging winning cooldown checkpoints (checkpoint-averaging-wsm) for additional gains."
    source_url: "https://arxiv.org/abs/2501.00656"
    locator: "Section 3-4 (Mid-training & Dolmino Mixes)"
  - source_label: "The Llama 3 Herd of Models (Meta, 2024)"
    date: "2024-07"
    scale:
      params_total: "405B dense (branching annealing evaluations)"
      tokens: "15.6T"
      precision: "bf16"
    outcome: positive
    metric: "annealing_data_mix_selection"
    delta: "Assessed candidate data sources and upsampling ratios by annealing small branch runs off live pre-training checkpoints on high-quality mixtures, reliably predicting downstream gains at 405B scale"
    notes: "Crucial where small proxy models (<1B) remain stuck near random chance on reasoning/math/code benchmarks."
    source_url: "https://arxiv.org/abs/2407.21783"
    locator: "Section 3.4.3 (Annealing)"
assumptions:
  relies_on:
    - "Shared mid-run checkpoint with intact optimizer states (ideally on a WSD constant-LR plateau rather than deep inside a cosine tail)"
    - "Sufficient cooldown token budget (typically 2%-10% of run length or 50B-200B tokens) so LR decay reveals real capability separation"
    - "Held-out clean evaluation suite decoupled from branch-selection benchmarks to prevent greedy overfitting"
  why_it_stalled: "Winners during short cooldown branches sometimes reflect surface formatting or late-stage recency effects rather than representation quality that generalizes to step-0 full pre-training, and selecting greedily across dozens of branches overfits validation benchmarks."
sources:
  - title: "2 OLMo 2 Furious"
    url: "https://arxiv.org/abs/2501.00656"
    kind: report
  - title: "The Llama 3 Herd of Models"
    url: "https://arxiv.org/abs/2407.21783"
    kind: report
---

## Problem & Motivation

Small proxy models (`<1B` params) in scaling ladders (`bpb-and-scaling-ladder-evals`) are notoriously blind to **emergent late-stage capabilities** like multi-step math, code synthesis, long-context retrieval, and subtle formatting shifts—where proxy models sit near random chance! Yet re-running a 7B–405B model from step `0` to test every new data mix, filter threshold, or annealing schedule costs millions of dollars.

**Mid-Run Checkpoint Branching (Microanneals)** unlocks *real-scale, matched-state A/B experiments* for **1%–3% of the cost** of a full run.

## Mechanism & Clean-Room Architecture

1. **Maintain a Live WSD Trunk (`wsd-schedule`):** Train the main model on a flat constant peak-LR plateau (or snapshot a healthy mid-run cosine checkpoint).
2. **Fork `K` Identical Matched-State Branches:** From the exact same trunk checkpoint `(model, optimizer, ema, rng_seed)` at token count `T_0`, launch `K` short parallel jobs varying **exactly one hypothesis** per branch (e.g., Control mix vs `+20%` math synthetic vs new web quality filter vs `eps` change vs LR decay shape).
3. **Rapid Cooldown (Annealing):** Decay LR sharply (linear or cosine-to-zero) over a short horizon `ΔT` (`10B–100B` tokens for 7B–13B; `40B–200B` tokens for 70B–405B+). Decaying LR collapses gradient noise immediately so downstream benchmarks cleanly separate branch winners!
4. **Always Include an Exact Control Branch:** Never compare Branch A against the *undecayed* trunk checkpoint—compare **exclusively** against a decayed Control branch using the baseline data mix over the identical `ΔT` token budget!
5. **Dual-Check Decision Gate:** Score every branch on **both** target downstream suites (OLMES/CORE/math/code) *and* held-out `domain-stratified-perplexity-paloma` so a data mix winning math doesn't silently break general web/multilingual fit. (Bonus: top branches can be weight-averaged via `checkpoint-averaging-wsm`!)

```python
from dataclasses import dataclass

@dataclass
class BranchSpec:
    name: str
    data_mix: dict
    decay_tokens: int = 50_000_000_000
    lr_decay_shape: str = "linear"  # "linear", "cosine", "sqrt"

def make_branch_lr_fn(peak_lr: float, branch_steps: int, shape: str = "linear"):
    """Cooldown LR schedule starting from shared WSD trunk peak_lr."""
    def lr_at(branch_step: int) -> float:
        p = min(1.0, max(0.0, branch_step / max(1, branch_steps)))
        if shape == "linear":
            return peak_lr * (1.0 - p)
        elif shape == "cosine":
            import math
            return peak_lr * 0.5 * (1.0 + math.cos(math.pi * p))
        elif shape == "sqrt":
            return peak_lr * (1.0 - p ** 0.5)
        raise ValueError(f"Unknown shape: {shape}")
    return lr_at

# Always launch Control first with identical RNG, trunk step T_0, and decay_tokens!
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Cosine Trunk Coupling:** Forking branches off a *cosine*-decaying trunk works, *but* branches taken at 30% vs 80% completion start at completely different learning rates and optimizer states—making cross-week comparisons noisy. A **WSD constant-LR plateau** yields far cleaner, apples-to-apples comparisons across time!
- **Branch-to-Trunk Generalization Fallacy:** A technique that wins a 50B-token *cooldown* branch (e.g., heavily upsampling textbook/QA data) often **hurts or overfits** if mixed into the entire 10T-token *step-0 pre-training* corpus! Validate step-0 changes separately on a small scaling ladder.
- **Multiple-Testing Eval Overfitting:** Sweeping 30 data-mix branches and picking whichever scores highest on MMLU/GSM8K/HumanEval silently overfits benchmark noise (standard error on 1K-item evals is ~1%–1.5%!). Always reserve an **unseen holdout benchmark suite** (never inspected during branch picking) to verify the final winner.
- **Missing Optimizer State on Fork:** Loading only `model.pt` without AdamW `m, v` moments causes an immediate transient loss spike over the first 2B–5B cooldown tokens, scrambling short-branch comparisons! Always clone full optimizer state cleanly (`load_state_dict`), resetting *only* the LR schedule and dataloader mixer cursor.
- **Shared Random Batch Order vs Independent Shuffles:** Using the exact same data-order RNG seed across branches reduces variance drastically on small `ΔT` runs, making subtle 0.005 BPB differences statistically separable!

## Knobs & Hyperparameters

| Knob | Typical Range | Effect & Tuning Rule |
|---|---|---|
| `cooldown_tokens` (`ΔT`) | `50B – 200B` (frontier) / `2B – 10B` (1B–3B) | Rule of thumb: `~2%–10%` of total pre-training tokens gives clean rank-order correlation. |
| `decay_shape` | `linear` / `sqrt` / `cosine` | `linear` or `1 - sqrt(p)` (WSD) often beats cosine on sharp cooldown final loss. |
| `fork_point` (`T_0`) | `>= 50%` of main run | Late forks capture richer emergent reasoning; earlier forks capture foundational representation effects. |
| `eval_seeds` / `n_items` | High-signal continuous BPB + OLMES | Prefer low-variance log-likelihood/BPB metrics alongside noisy generative pass@1 scores. |
| `max_branches_before_holdout` | `<= 10` per cycle | Limits greedy selection bias against public benchmarks. |

## 100-Step Smoke Test

1. Fork two branches (`control` and `clone_check`) from the same checkpoint at step `T_0` with identical config and RNG seeds.
2. Run 100 cooldown steps and assert both branches match **loss, grad norm, LR trajectory, and eval BPB identically** (proves clean optimizer cloning, zero leaked trunk state, and exact LR reset!).
3. Confirm dataloader mixer starts cleanly on the *new* branch mix at offset `0` without colliding with trunk shard cursors (`stateful-dataloader-resumption-bugs`).

## When NOT to Use

- Do **not** use short cooldown branches to judge **architectural** changes (different norms, attention variants, or tokenizer swaps) that require adapting from step `0`.
- Do **not** trust a single 5B-token branch winner on noisy generative evals (`GSM8K` 0-shot accuracy differences `< 1.5%` are often pure noise)—pair with low-variance BPB/Paloma metrics.
