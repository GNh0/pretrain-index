---
id: token-sum-gradient-accumulation-fix
name: "Token-Sum Global Normalization for Gradient Accumulation (vs Micro-Batch Mean Bug)"
category: objectives-losses
modalities:
  - modality-agnostic
era: 2024
summary: "Fixes the silent gradient-accumulation bias caused by averaging micro-batch mean losses (`sum(loss_m / N_m) / K`) when active token counts vary across micro-batches or DP ranks, replacing it with exact global token-sum normalization (`sum(sum_loss_m) / sum(N_m)`)."
optimizes:
  - sample-efficiency
  - stability
evidence_tier: T1_replicated_ablation
aliases:
  - num_items_in_batch fix
  - Exact Gradient Accumulation
  - Global Token Loss Normalization
secondary_categories:
  - training-stability
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
step_overhead: low
blast_radius: optimizer-loop
symptoms_addressed:
  - val-downstream-mismatch
  - loss-spike
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - document-packing-intra-doc-masking
    - batch-invariant-deterministic-kernels
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Fixing Gradient Accumulation (HuggingFace Blog, 2024)"
    date: "2024-10"
    scale:
      params_total: "7B-class & general SFT/pretraining verification"
      precision: "bf16"
    outcome: positive
    metric: "loss_curve_parity_with_full_batch"
    delta: "Eliminated measurable loss divergence and silent overweighting of short/padded micro-batches across Transformers, TRL, and Axolotl trainers by normalizing summed per-token CE by total `num_items_in_batch` across the accumulation window"
    notes: "Also affects multi-GPU DP/FSDP whenever `loss.mean()` is averaged across ranks holding unequal active token counts."
    source_url: "https://huggingface.co/blog/gradient_accumulation"
    locator: "Full article (Benchmark & Root Cause Analysis)"
assumptions:
  relies_on:
    - "Target masks (`ignore_index=-100`, padding, FIM/assistant-only masking, or variable packed document lengths) produce unequal active token counts across micro-batches or DP ranks."
    - "Training loop can pre-count active tokens across the full accumulation step (or normalize gradients before `optimizer.step()`)."
  why_it_stalled: "Never stalled conceptually — simply an ubiquitous silent bug baked into copy-pasted PyTorch training scripts (`loss = output.loss / grad_accum_steps; loss.backward()`) that passes unit tests on fixed-length unmasked pretraining batches and silently corrupts SFT, mid-training, and variable-length packed runs."
sources:
  - title: "Fixing Gradient Accumulation — HuggingFace Blog"
    url: "https://huggingface.co/blog/gradient_accumulation"
    kind: blog
---

## Problem & Motivation

Nearly every textbook PyTorch training loop computes gradient accumulation as:

```python
loss = F.cross_entropy(logits, targets, ignore_index=-100, reduction="mean")
(loss / grad_accum_steps).backward()
```

When every micro-batch has the **exact same number of valid tokens** (e.g., dense fixed-length pretraining without padding or loss masking), that equals the true full-batch gradient. The moment active token counts differ — dynamic padding, variable-length sequence packing with tail truncation, FIM/prefix-LM masking, SFT assistant-only loss masks, or selective token losses (`rho1-selective-token-loss`, `goldfish-loss-memorization-mitigation`) — **taking the mean of means silently overweights short micro-batches**!

Example: if micro-batch A has `10` valid tokens and micro-batch B has `1,000` valid tokens, each token in A receives **100× larger gradient weight** than each token in B. Worse, the exact same bug happens across DDP/FSDP ranks when each rank averages its local `mean()` before the implicit all-reduce average across `world_size`.

## Mechanism & Clean-Room Architecture

To guarantee exact mathematical equivalence between accumulated micro-batches and a single giant full batch:

1. Compute the **total active token count** $T_{\text{global}} = \sum_{r=1}^{W} \sum_{m=1}^{K} N_{r,m}$ across all `grad_accum_steps` ($K$) and all data-parallel ranks ($W$) for the current optimizer step.
2. In each micro-batch $m$, compute **summed** cross-entropy (`reduction="sum"`).
3. Divide by $T_{\text{global}}$ (and multiply by `world_size` if DDP/FSDP automatically divides gradients by `world_size` during all-reduce!).

$$
\nabla_\theta \mathcal{L}_{\text{exact}} = \frac{1}{T_{\text{global}}} \sum_{r=1}^{W} \sum_{m=1}^{K} \sum_{t=1}^{N_{r,m}} \nabla_\theta \ell_{r,m,t}
$$

```python
import torch
import torch.distributed as dist
import torch.nn.functional as F

def exact_grad_accum_step(
    model,
    micro_batches: list[tuple[torch.Tensor, torch.Tensor]],  # [(input_ids, targets), ...]
    ignore_index: int = -100,
    use_ddp: bool = False,
):
    device = micro_batches[0][0].device
    # 1. Pre-count active (non-ignored) tokens across all micro-batches in this step
    local_active = sum(int((targets != ignore_index).sum().item()) for _, targets in micro_batches)
    active_tensor = torch.tensor(local_active, dtype=torch.float64, device=device)
    if use_ddp and dist.is_initialized():
        dist.all_reduce(active_tensor, op=dist.ReduceOp.SUM)
        world_size = dist.get_world_size()
    else:
        world_size = 1
    global_active = max(active_tensor.item(), 1.0)

    # 2. Accumulate raw summed CE scaled strictly by global_active
    total_loss_sum = 0.0
    for input_ids, targets in micro_batches:
        logits = model(input_ids)
        loss_sum = F.cross_entropy(
            logits.view(-1, logits.size(-1)).float(),
            targets.view(-1),
            ignore_index=ignore_index,
            reduction="sum",
        )
        # Multiply by world_size to cancel DDP/FSDP's 1/world_size gradient averaging!
        scaled = loss_sum * (world_size / global_active)
        scaled.backward()
        total_loss_sum += float(loss_sum.detach().item())

    return total_loss_sum / max(local_active, 1)  # true local mean CE for logging
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Forgetting to cancel DDP/FSDP `1/world_size` reduction:** If you divide `loss_sum` by `global_active` (already summed over all ranks) *and* let DDP average gradients across `world_size`, you shrink your effective gradient norm by `1/world_size`! Always multiply by `world_size` (or switch DDP/FSDP to `SUM` reduction hook) so the final averaged gradient equals `sum_ranks / global_active`.
- **Logging the wrong loss value:** Printing `scaled.item()` prints a tiny number scaled by `1 / grad_accum_steps`. Always accumulate detached `loss_sum` and divide by `local_active` (or global `all_reduce`d sum/count) for human-readable loss curves.
- **FP16/BF16 overflow on `reduction="sum"`:** Summing CE over a large micro-batch (e.g. `16384 * 5 nats = 81920`) exceeds FP16 max (`65504`)! Always compute `cross_entropy` in **FP32** before scaling down by `global_active`.
- **Hidden loss-masking with constant micro-batch shapes:** Even when `input_ids` has fixed shape `[B, L]` via sequence packing, masking out prompt tokens, document boundaries, or Goldfish tokens makes `N_m` fluctuate dramatically — causing silent drift between `grad_accum=1` and `grad_accum=8`!
- **Sequence-level vs. token-level loss:** In RL/DPO or short-answer SFT, practitioners sometimes *intentionally* want per-sample equal weight rather than per-token equal weight — decide explicitly which objective you mean rather than letting micro-batch boundaries dictate it randomly.

## Knobs & Hyperparameters

| Knob | Safe Default | Typical Range | Coupling / Retuning Notes |
|---|---|---|---|
| `reduction` | `"sum"` divided by `global_active` | Exact global sum/count | Zero new hyperparameters; purely removes a gradient estimator bug. |
| `global_active` dtype | `float64` (scalar) | `float32 / float64` | Prevents precision loss when accumulating tens of millions of tokens. |
| `ignore_index` | `-100` | `-100` (match collator) | Ensure shifted labels (`targets = input_ids[:, 1:]`) align before counting active tokens. |

## 100-Step Smoke Test

1. Run **1 forward/backward step** on a synthetic 2-micro-batch dataset where micro-batch 1 has `5` valid tokens and micro-batch 2 has `500` valid tokens (`ignore_index=-100` everywhere else).
2. Compare resulting parameter gradients against running both micro-batches concatenated in a single `grad_accum=1` pass: relative L2 difference must be **`< 1e-5` (FP32) / `< 1e-2` (BF16)** — if it differs by `>10%`, you still have micro-batch mean averaging leaking in.
3. Repeat across 2 GPUs with unequal valid token counts per rank to verify DDP/FSDP `world_size` compensation.

## When NOT to Use

- No downside in standard supervised/causal pretraining — only skip the extra `all_reduce` token count sync if your pipeline **provably guarantees** constant valid token count in every single micro-batch on every rank (e.g., dense packed pretraining with zero padding and zero loss masking).
