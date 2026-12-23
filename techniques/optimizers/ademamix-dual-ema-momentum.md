---
id: ademamix-dual-ema-momentum
name: "AdEMAMix (Dual Fast + Slow EMA Momentum)"
category: optimizers
modalities:
  - modality-agnostic
era: 2024
summary: "Adds a slow first moment to AdamW and ramps its contribution. Long histories can improve token efficiency at the cost of another full-size state tensor."
optimizes: [sample-efficiency, compute-efficiency]
evidence_tier: T2_single_ablation
aliases:
  - AdEMAMix
  - Dual EMA AdamW
secondary_categories:
  - training-stability
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off: [systems-throughput, stability]
step_overhead: moderate
blast_radius: optimizer-loop
symptoms_addressed:
  - slow-convergence
  - late-stage-plateau
edges:
  requires: []
  synergizes_with:
    - cosine-lr-schedule
    - quantized-optimizer-states-8bit
  conflicts_with: []
  evolved_from:
    - adamw-decoupled
observations:
  - source_label: "The AdEMAMix Optimizer: Better, Faster, Older (Pagliardini, Ablin & Grangier, Apple, 2024)"
    date: "2024-09"
    scale:
      params_total: "1.3B (plus 110M-335M ablations & ViT)"
      tokens: "101B vs 197B baseline"
      precision: "bf16"
    outcome: positive
    metric: "data_efficiency_to_target_val_loss"
    delta: "1.3B LLM trained with AdEMAMix on 101B tokens matched AdamW trained on 197B tokens (~1.95x data efficiency)"
    notes: "The paper reports slower forgetting and uses warmup schedules for `alpha` and `beta3`."
    source_url: "https://arxiv.org/abs/2409.03137"
    locator: "Abstract, Section 3-4"
assumptions:
  relies_on:
    - "Extra HBM headroom is available for a third optimizer state buffer (`m2`, +50% moment memory vs AdamW) unless quantized to 8-bit/BF16."
    - "Choose the slow half-life relative to the number of optimizer updates."
  why_it_stalled: "An additional moment increases memory traffic, and long histories may span changes in the training distribution."
sources:
  - title: "The AdEMAMix Optimizer: Better, Faster, Older"
    url: "https://arxiv.org/abs/2409.03137"
    kind: paper
  - title: "ml-ademamix Official Reference Repository"
    url: "https://github.com/apple-aiml-research/ml-ademamix"
    kind: repository
---

## Mechanism

AdEMAMix adds a slow gradient EMA to AdamW. Only the fast first moment and the shared second moment receive bias correction. Ramping the slow weight `alpha` while increasing the slow half-life lets recent gradients steer early updates. The slow buffer adds four bytes per parameter in FP32, taking moment storage from eight to twelve bytes before sharding.

## Minimal Clean-Room Pseudocode

Use dense FP32 master parameters and unscaled gradients. This version counts updates per parameter, so a missing gradient pauses that parameter's warmup and decay. All three buffers and the counter are saved by `state_dict()`.

```python
import math
import torch

class AdEMAMix(torch.optim.Optimizer):
    def __init__(self, params, lr=3e-4, betas=(0.9, 0.95, 0.9999), alpha=5.,
                 warmup=50000, eps=1e-8, weight_decay=0.1):
        b1, b2, b3 = betas
        if not (0 < b1 <= b3 < 1 and 0 <= b2 < 1):
            raise ValueError("Invalid EMA coefficients")
        if min(lr, alpha, warmup, weight_decay) < 0 or eps <= 0:
            raise ValueError("Invalid optimizer settings")
        defaults = dict(lr=lr, betas=betas, alpha=alpha, warmup=warmup,
                        eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2, b3 = group["betas"]
            lr, warmup = group["lr"], group["warmup"]
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                if g.layout != torch.strided or p.dtype != torch.float32:
                    raise ValueError("Expected dense FP32 master parameters and gradients")
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    for name in ("fast", "slow", "v"):
                        state[name] = torch.zeros_like(p)
                state["step"] += 1
                t = state["step"]
                f = min(1., t / warmup) if warmup else 1.
                half_life = math.log(0.5) * ((1 - f) / math.log(b1) + f / math.log(b3))
                slow_beta = 0.5 ** (1 / half_life)
                fast = state["fast"].lerp_(g, 1 - b1)
                slow = state["slow"].lerp_(g, 1 - slow_beta)
                v = state["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
                numerator = (fast / (1 - b1**t)).add_(slow, alpha=f * group["alpha"])
                denom = (v / (1 - b2**t)).sqrt_().add_(group["eps"])
                p.mul_(1 - lr * group["weight_decay"])
                p.addcdiv_(numerator, denom, value=-lr)
        return loss
```

## Practitioner Gotchas

**Small-corpus / OOD calibration warning.** On narrow or multi-epoch data, a large slow contribution (`alpha=5.0–8.0`) can reinforce recurring patterns as LR approaches zero. AdamW shrinkage `lr * weight_decay` also vanishes. In-domain validation loss can improve while out-of-distribution perplexity or calibration worsens. Treat this as a risk to test. Compare held-out mixed-domain NLL and a calibration metric such as top-token reliability at matched token counts. Try `alpha=1.0–2.0` and a nonzero LR floor, varying one at a time.

For throughput, bucket active tensors by device, dtype, group settings and step. Batch moment updates with `torch._foreach_lerp_` and `torch._foreach_addcmul_` where supported. These private APIs can change and still require temporaries. Compare the entire step with `torch.optim.AdamW(..., fused=True)` on supported devices. Per-parameter Python loops can dominate small tensors.

## Knobs & Hyperparameters

Set `warmup` from the actual update budget, often the whole run. At `beta3=0.9999` the final half-life is about 6,931 updates. Try `0.99–0.999` for short runs. Keep moments in FP32 to resolve small increments. Retune LR against AdamW through the end of cooldown.

## 100-Step Smoke Test

Set `alpha=0` and compare against AdamW with identical gradients, LR, decay, epsilon and first two betas within FP32 tolerance. Then enable the slow term, check finite states and compare a resumed trajectory to uninterrupted training.

## When NOT to Use

Skip the third buffer if it forces a smaller effective batch or excessive offload. After an abrupt domain switch, compare a reset slow buffer with carrying old momentum before relying on long memory.
