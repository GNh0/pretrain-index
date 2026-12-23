---
id: rlp-and-quiet-star-reasoning-pretraining
name: "Verifier-Free RL & Internal Thought Pretraining (RLP & Quiet-STaR)"
category: objectives-losses
modalities:
  - text
era: 2025
summary: "Brings reinforcement learning and latent reasoning directly into pretraining/mid-training by treating sampled chains-of-thought (RLP) or parallel per-token thoughts (Quiet-STaR) as exploratory actions rewarded by dense, verifier-free information gain on the observed future text tokens."
optimizes:
  - downstream-inference
  - sample-efficiency
evidence_tier: T2_single_ablation
aliases:
  - RLP
  - Reinforcement Learning Pretraining
  - Quiet-STaR
  - Internal Rationale Pretraining
secondary_categories:
  - data-mixing-curriculum
scale_regimes:
  - small-mid
  - large
scaling_verdict: untested-at-scale
trades_off:
  - systems-throughput
  - compute-efficiency
step_overhead: high-unless-fused
blast_radius: optimizer-loop
symptoms_addressed:
  - val-downstream-mismatch
  - late-stage-plateau
edges:
  requires: []
  synergizes_with:
    - reasoning-cot-midtraining-corpora
    - mid-training-annealing-cooldown
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "RLP: Reinforcement as a Pretraining Objective (Hatamizadeh et al., NVIDIA/CMU/Stanford, ICLR 2026)"
    date: "2025-10"
    scale:
      params_total: "Qwen3 / Nemotron-class mid-training"
      precision: "bf16"
    outcome: positive
    metric: "math_science_and_reasoning_benchmarks"
    delta: "Dense verifier-free information-gain reward (delta log-prob of next token conditioned on CoT vs bare context) built durable reasoning gains that persisted and amplified through subsequent post-training/RLVR"
    notes: "Applicable to ordinary raw text streams without requiring ground-truth problem verifiers."
    source_url: "https://arxiv.org/abs/2510.01265"
    locator: "Abstract, Section 2-4"
  - source_label: "Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking (Zelikman et al., 2024)"
    date: "2024-03"
    scale:
      params_total: "7B (Mistral-7B continued pretraining)"
      precision: "bf16"
    outcome: positive
    metric: "GSM8K_and_CommonsenseQA_zero_shot"
    delta: "Parallel token-wise internal thought rollouts improved zero-shot GSM8K and CommonsenseQA accuracy using REINFORCE over future-token log-likelihood improvement"
    notes: "Required learned `<|startofthought|>`/`<|endofthought|>` tokens and mixing head to blend thought-conditioned and base logits."
    source_url: "https://arxiv.org/abs/2403.09629"
    locator: "Section 3-4, Table 1"
assumptions:
  relies_on:
    - "Base model already assigns coherent linguistic probabilities (typically applied as late pretraining / mid-training rather than from random init)."
    - "Rollout sampler and KV-cache engine can generate short thoughts efficiently alongside teacher-forced scoring."
  why_it_stalled: "On-policy sampling during pretraining costs orders of magnitude more FLOPs per observed document token than teacher-forced cross-entropy, restricting RLP/Quiet-STaR to targeted mid-training or reasoning-focused late pretraining phases."
sources:
  - title: "RLP: Reinforcement as a Pretraining Objective"
    url: "https://arxiv.org/abs/2510.01265"
    kind: paper
  - title: "Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking"
    url: "https://arxiv.org/abs/2403.09629"
    kind: paper
---

## Problem & Motivation

Standard pretraining treats every token prediction as a single forward pass with zero internal deliberation, delaying reinforcement learning and multi-step reasoning until post-training (RLHF/RLVR), which relies on scarce domain-specific verifiers (math/code unit tests). **RLP** and **Quiet-STaR** solve this by turning **ordinary raw text** into a dense, verifier-free RL environment: before predicting observed token $x_{t+1}$, the model generates an exploratory thought / chain-of-thought $z_t$ and receives a reward equal to how much $z_t$ improved its prediction of $x_{t+1}$ (information gain).

## Mechanism & Clean-Room Architecture

Given prefix context $x_{\le t}$ and ground-truth next token $x_{t+1}$ (or short future window $x_{t+1:t+k}$):

1. **Baseline log-likelihood (no thought):** Compute $b_t = \log p_{\text{ref}}(x_{t+1} \mid x_{\le t})$ (detached / EMA baseline).
2. **Exploratory thought rollouts:** Sample $G$ reasoning chains $z_t^{(g)} \sim \pi_\theta(\cdot \mid x_{\le t})$ (using parallel attention masking in Quiet-STaR or group rollouts / GRPO-style advantage normalization in RLP).
3. **Information-gain reward:** Score each rollout by the likelihood gain on the true continuation:

$$
r^{(g)} = \log p_\theta\big(x_{t+1} \mid x_{\le t},\, z_t^{(g)}\big) - \log p_{\text{ref}}\big(x_{t+1} \mid x_{\le t}\big)
$$

4. **Policy gradient + CE update:** Normalize rewards within the group via $A^{(g)} = (r^{(g)} - \bar{r}) / (\sigma_r + \epsilon)$, update the thought policy via REINFORCE / PPO / GRPO clipped objective (with KL penalty to prevent drift), and optionally retain standard CE loss on the true continuation so base generation stays calibrated.

```python
import torch
import torch.nn.functional as F

def rlp_information_gain_step(
    base_next_logprob: torch.Tensor,     # [B] log p_ref(x_{t+1} | x_{<=t}), detached
    thought_next_logprobs: torch.Tensor, # [B, G] log p_theta(x_{t+1} | x_{<=t}, z^(g))
    thought_seq_logprobs: torch.Tensor,  # [B, G] sum log pi_theta(z^(g) | x_{<=t})
    ref_thought_logprobs: torch.Tensor,  # [B, G] detached ref policy logprob for KL
    kl_beta: float = 0.01,
    ce_weight: float = 1.0,
):
    # Dense verifier-free information-gain reward
    with torch.no_grad():
        rewards = thought_next_logprobs.detach() - base_next_logprob[:, None]  # [B, G]
        mean_r = rewards.mean(dim=-1, keepdim=True)
        std_r = rewards.std(dim=-1, keepdim=True).clamp_min(1e-4)
        advantages = (rewards - mean_r) / std_r

    # Policy gradient on sampled CoT + simple KL penalty (Schulman k3 estimator)
    pg_loss = -(advantages * thought_seq_logprobs).mean()
    log_ratio = (ref_thought_logprobs - thought_seq_logprobs).clamp(-10.0, 10.0)
    kl_loss = (torch.exp(log_ratio) - log_ratio - 1.0).mean()
    # Prediction loss encouraging model to actually use generated thoughts
    pred_ce = -thought_next_logprobs.mean()
    return pg_loss + kl_beta * kl_loss + ce_weight * pred_ce
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Reward hacking / future-token hallucination collapse:** Without KL regularization (`kl_beta > 0`) and clipping/reward centering, thoughts collapse to either empty boilerplate or degenerate strings that simply shift logits toward high-frequency tokens. Monitor thought entropy and mean information gain `rewards.mean()` continuously.
- **Unbounded rollout cost:** Generating `G = 4–16` thoughts of length `T_think = 16–2048` at **every** token position multiplies FLOPs drastically over plain CE. In practice, RLP samples selected positions/windows on high-value reasoning documents during late pretraining / mid-training.
- **Cold-start failure:** Running RLP/Quiet-STaR from random initialization yields meaningless random thoughts and pure gradient noise. Always start from a coherent pretrained checkpoint (`>= 100B+` tokens seen or existing base model).
- **Thought-length explosion vs. collapse:** Penalize overly repetitive/degenerate thoughts or enforce a max thought budget; inspect actual sampled thought strings qualitatively every few hundred steps.

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `group_size` (`G`) | `4 – 8` | `2 – 16` | Larger `G` cuts REINFORCE/GRPO advantage variance linearly with rollout cost. |
| `kl_beta` | `0.01 – 0.04` | `0.001 – 0.1` | Too low causes thought gibberish; too high freezes exploration. |
| `think_budget` | `8 – 16` (Quiet-STaR) / `256 – 2048` (RLP) | `4 – 2048` | Match to available rollout inference throughput. |
| `mix_ratio_ce` | Always retain standard CE branch (`>= 50%` batch or `ce_weight=1.0`) | `0.5 – 1.0` | Prevents base token distribution drift on non-reasoning text. |

## 100-Step Smoke Test

1. Confirm `rewards.mean()` starts near `0.0` (random thought helps ~half the time, hurts ~half) and trends **positive** (`> +0.05` nats) within 100–300 steps.
2. Print 5 decoded thoughts from real prompts: confirm they stay readable, non-empty, and semantically relevant to the context (not repeating one token or emitting padding).
3. Assert `base_next_logprob.requires_grad == False` and `advantages.requires_grad == False` (preventing trivial gradient cheating through the baseline).

## When NOT to Use

- Do **not** apply from scratch at step 0 or across an entire multi-trillion-token Stage 1 corpus — teacher-forced CE + curated synthetic CoT (`reasoning-cot-midtraining-corpora`) is far cheaper per FLOP in early pretraining.
- Avoid on severely memory/throughput-constrained clusters without fast inference/rollout batching support.
