---
id: muon-optimizer
name: Muon (MomentUm Orthogonalized by Newton-Schulz)
hardware_backends: [hardware-agnostic, apple-mlx]
category: optimizers
modalities:
  - text
  - vision
era: 2024
summary: "Applies Newton–Schulz iterations to momentum on hidden matrices, keeping embeddings, the output head and vectors on AdamW. Convergence gains must cover extra matrix products and communication."
optimizes: [compute-efficiency, sample-efficiency]
evidence_tier: T1_replicated_ablation
aliases:
  - Muon
  - Orthogonalized Momentum
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: [stability, systems-throughput]
step_overhead: high-unless-fused
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - qk-norm
    - wsd-schedule
  conflicts_with: []
  evolved_from:
    - adamw-decoupled
    - shampoo-and-soap-preconditioning
observations:
  - source_label: "modded-nanogpt (Keller Jordan)"
    date: "2024-10"
    scale:
      params_total: "124M"
    outcome: neutral
    metric: "recipe_adoption"
    delta: "The record log lists the introduction of Muon and subsequent optimizer refinements."
    notes: "Successive records do not isolate the step throughput of eager Muon against fused AdamW."
    source_url: "https://github.com/KellerJordan/modded-nanogpt"
    locator: "README record log, entries 3 and 4"
  - source_label: "Muon is Scalable for LLM Training / Moonlight (Liu et al., Moonshot AI)"
    date: "2025-02"
    scale:
      params_total: "399M-1.5B dense (Llama architecture, excl. embeddings)"
      tokens: "8.92B-38.91B"
      precision: "bf16"
    outcome: positive
    metric: "isoflop_compute_efficiency"
    delta: "~2x computational efficiency vs AdamW on scaling-law ablations when adding weight decay + update-RMS matching"
    notes: "Showed vanilla Muon degrades over long horizons without decoupled weight decay and aspect-ratio RMS scaling matching AdamW (~0.2 * sqrt(max(A, B)))."
    source_url: "https://arxiv.org/abs/2502.16982"
    locator: "Section 2-3, Figure 1-3, Table 2"
  - source_label: "TinyStories on an M1 Pro (VincentLi1, MLX 0.33.0)"
    date: "2026-12"
    scale:
      params_total: "9.7M (9,703,680)"
      tokens: "22,167,552 vs 19,734,528"
      seq_len: 512
      precision: "BF16 compute, FP32 master weights"
      hardware: "Apple M1 Pro, 14-core GPU, 16 GB"
    outcome: mixed
    metric: "tinystories_val_loss_900s"
    delta: "AdamW to Muon: 1.670826 to 1.614503 (-0.056323 nats/token), throughput 24,625 to 21,924 tokens/s."
    notes: "TinyStories V2 selection cross-entropy after 900 active training seconds. One tuning seed (191), 6,144 tokens/step, 131,072 validation tokens. Muon on hidden matrices only, five BF16 Newton-Schulz steps with separate Q/K/V. The RMS-match coefficient was 0.35 vs Moonlight's 0.2. AdamW retained for embeddings and norm gains. Same schedule, fewer tokens."
    source_url: "https://github.com/VincentLi1/tinystories-pretrain-index/blob/d5593168bdfc11ca41a7c50c83205edd7748bb64/RESULTS.md"
    locator: "Index-assisted trials, index.r1 vs index.r3 (linked result.json files)"
sources:
  - title: "modded-nanogpt"
    url: "https://github.com/KellerJordan/modded-nanogpt"
    kind: repository
  - title: "Muon is Scalable for LLM Training"
    url: "https://arxiv.org/abs/2502.16982"
    kind: paper
---

## Mechanism

Muon reshapes the singular values of a hidden matrix's momentum direction with a short Newton–Schulz (NS) polynomial iteration. The result approximates a polar factor. Small singular values may stay small and the quintic can overshoot one. Each matrix needs one persistent momentum tensor plus temporary products. Fewer updates to a target loss can coexist with slower steps.

## Minimal Clean-Room Pseudocode

This dense FP32 reference uses Nesterov momentum and Moonlight-style RMS scaling. Run it outside autocast, after gradient accumulation, unscaling and clipping. Pass the actual hidden `nn.Linear` modules as an allowlist and the output projection separately. An embedding tied to the output appears once in AdamW.

```python
import math
import torch
from torch import nn

def newton_schulz(g, steps=5):
    # Last two axes are matrix axes. Each batch element gets its own norm.
    tall = g.size(-2) > g.size(-1)
    x = (g.mT if tall else g).float()
    x = x / x.norm(dim=(-2, -1), keepdim=True).clamp_min(1e-7)
    for _ in range(steps):
        gram = x @ x.mT
        poly = -4.775 * gram + 2.0315 * (gram @ gram)
        x = 3.4445 * x + poly @ x
    return x.mT if tall else x

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=3e-4, momentum=0.95, weight_decay=0.1,
                 ns_steps=5, target_rms=0.2):
        if not 0 <= momentum < 1 or min(lr, weight_decay, target_rms) < 0 or ns_steps < 1:
            raise ValueError("Invalid Muon hyperparameters")
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                        ns_steps=ns_steps, target_rms=target_rms, row_sizes=None)
        super().__init__(params, defaults)
        for group in self.param_groups:
            for p in group["params"]:
                if p.ndim != 2 or p.dtype != torch.float32:
                    raise ValueError("Expected FP32 hidden matrices")
                sizes = group["row_sizes"]
                if sizes is not None and (not sizes or min(sizes) <= 0 or sum(sizes) != p.size(0)):
                    raise ValueError("Invalid output row partition")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, beta = group["lr"], group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.layout != torch.strided:
                    raise ValueError("Muon requires dense gradients")
                state = self.state[p]
                if "momentum" not in state:
                    state["momentum"] = torch.zeros_like(p)
                m = state["momentum"]
                m.lerp_(p.grad, 1 - beta)
                direction = p.grad.lerp(m, beta)
                sizes = group["row_sizes"] or (p.size(0),)
                p.mul_(1 - lr * group["weight_decay"])
                for w, g in zip(p.split(sizes), direction.split(sizes)):
                    scale = group["target_rms"] * math.sqrt(max(w.shape))
                    w.add_(newton_schulz(g, group["ns_steps"]), alpha=-lr * scale)
        return loss

def split_optimizers(model, hidden_linears, lm_head, lr=3e-4, wd=0.1, partitions=None):
    excluded = set(lm_head.parameters())
    for module in model.modules():
        if isinstance(module, (nn.Embedding, nn.EmbeddingBag)):
            excluded.add(module.weight)
            if module.sparse:
                raise ValueError("Route sparse gradients to a separate optimizer")
    hidden = {m.weight for m in hidden_linears if isinstance(m, nn.Linear)} - excluded
    partitions = {} if partitions is None else partitions
    matrices, decay, no_decay = [], [], []
    for p in model.parameters():  # deduplicated, deterministic order for checkpointing
        if not p.requires_grad:
            continue
        if p.ndim == 2 and p in hidden:
            matrices.append(dict(params=[p], row_sizes=partitions.get(p)))
        elif p.ndim < 2:
            no_decay.append(p)
        else:
            decay.append(p)
    if not matrices or not (decay or no_decay):
        raise ValueError("Expected both hidden matrices and auxiliary parameters")
    aux = [dict(params=decay, weight_decay=wd), dict(params=no_decay, weight_decay=0.)]
    return Muon(matrices, lr=lr, weight_decay=wd), torch.optim.AdamW(aux, lr=lr)
```

For example, call `split_optimizers(model, model.blocks.modules(), model.lm_head)` if the blocks contain only intended hidden linears. Zero gradients on both optimizers, backpropagate once, then step both and checkpoint both states. With loss scaling, coordinate overflow skips across the two groups. Unshard before NS or use a distributed implementation that computes the same matrix products.

## Practitioner Gotchas

**Wall-clock / tiny-tensor warning.** Below 50M parameters or on short budgets, many small eager NS products can dominate launch time. Stress-test a **15–45% drop in step throughput** against `torch.optim.AdamW(..., fused=True)` where supported. This planning range is unverified across backends. Moonlight reports a different distributed implementation. Time synchronized runs at the same tokens per update and include cold-start cost in time to target.

Blindly adding `@torch.compile` to a dynamic-shape helper can trigger expensive specialization for `qkv`, `proj`, `mlp_up` and `mlp_down`. Group equal shapes across layers and stack on a batch axis. Compare 4 vs 5 NS iterations to save one round of matrix products. Check quality again after either change. On lazy backends force execution before stopping the timer.

## Hyperparameter Knobs & Safe Defaults

Start with momentum `0.95`, five iterations and `target_rms=0.2`. Sweep LR and decay around a tuned AdamW baseline. The scale multiplies only the direction. Monitor weight RMS and attention logits for drift. Test BF16 matmuls against FP32 where supported.

## 100-Step Smoke Test

Check disjoint groups covering every trainable parameter, one update per tied weight and unchanged parameters with missing gradients. Compare batched NS to separate calls on tall, wide and zero inputs. Track finite direction RMS before LR and decay, validation loss per token and tokens per second.

## When NOT to Use

Keep the tuned baseline if NS launches, compilation or gathering full matrices erase the convergence gain. Avoid applying this matrix rule to arbitrary flattened shards, sparse tables or norm gains.
