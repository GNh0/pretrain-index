---
id: schedule-free-optimization
name: Schedule-Free AdamW / SGD (Primal-Dual Iterate Averaging)
category: optimizers
modalities:
  - modality-agnostic
era: 2024
summary: "Eliminates explicit LR decay schedules by interpolating between a fast primal iterate z and a Polyak-Ruppert averaged iterate x (evaluating gradients at y = (1-beta)*z + beta*x), allowing stopping at any step—while requiring careful comparison against WSD cooldowns at multi-trillion LLM scale."
optimizes:
  - sample-efficiency
  - compute-efficiency
evidence_tier: T1_replicated_ablation
aliases:
  - Schedule-Free AdamW
  - SF-AdamW
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off: []
step_overhead: moderate
blast_radius: optimizer-loop
symptoms_addressed:
  - hp-transfer-failure
  - late-stage-plateau
edges:
  requires: []
  synergizes_with:
    - adamw-decoupled
  conflicts_with:
    - cosine-lr-schedule
  evolved_from:
    - adamw-decoupled
observations:
  - source_label: "The Road Less Scheduled (Defazio et al., Meta FAIR, NeurIPS 2024)"
    date: "2024-05"
    scale:
      params_total: "GPT-2 / Vision / AlgoPerf MLCommons winning benchmark"
      precision: "bf16"
    outcome: positive
    metric: "val_loss_without_decay_schedule"
    delta: "Matched or outperformed tuned cosine decay across 28 vision/LM/MLCommons workloads with zero stopping-horizon T required, winning the AlgoPerf external tuning track"
    notes: "Must call optimizer.eval() before validation/checkpointing to swap weights from y to the averaged iterate x!"
    source_url: "https://doi.org/10.52202/079017-0320"
    locator: "Section 2-4, Table 1-2"
sources:
  - title: "The Road Less Scheduled"
    url: "https://doi.org/10.52202/079017-0320"
    kind: paper
---

## Mechanism

Classic momentum tracks a moving average of *gradients*; **Schedule-Free Optimization** replaces momentum with an online **interpolation between two weight iterates** (`z` updated by base optimizer steps, and `x` the running average of `z`):
1. Evaluate forward/backward gradients at the interpolated point `y_t = (1 - beta) * z_t + beta * x_t`.
2. Update `z_{t+1}` via standard AdamW (without `beta1` momentum!) using `grad(y_t)` at constant LR (after linear warmup).
3. Update the averaged iterate `x_{t+1} = (1 - c_{t+1}) * x_t + c_{t+1} * z_{t+1}` with `c_{t+1} = lr_{t+1}^2 / sum_{i=1}^{t+1} lr_i^2` (using the step's LR; in the unweighted special case `c_{t+1} = 1 / (t + 1)`).
4. At evaluation or checkpoint export, switch model parameters from `y` to **`x`**!

## Minimal Clean-Room Pseudocode

```python
import math
import torch

@torch.no_grad()
def schedule_free_adamw_step(
    y: torch.Tensor,          # model param (holds y_t during train, swap to x_t on .eval())
    z: torch.Tensor,          # primal iterate state (replaces Adam m buffer)
    v: torch.Tensor,          # Adam second moment buffer
    grad: torch.Tensor,       # gradient evaluated at y_t
    step: int,                # 1-indexed step (t + 1)
    lr: float,                # current scheduled LR (linear warmup -> constant peak)
    weight_sum: float,        # running sum_{i=1}^{step} lr_i^2
    beta: float = 0.9,
    beta2: float = 0.95,
    wd: float = 0.1,
    eps: float = 1e-8,
) -> float:
    # 1. Update second moment and apply decoupled WD to primal iterate z
    v.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
    denom = (v.sqrt() / math.sqrt(1.0 - beta2 ** step)).add_(eps)

    # 2. Recover x_t from y_t = (1 - beta) * z_t + beta * x_t
    weight_sum_new = weight_sum + lr * lr
    ckp1 = (lr * lr) / weight_sum_new  # c_{t+1} = lr_{t+1}^2 / sum_{i<=t+1} lr_i^2
    x = (y - (1.0 - beta) * z) / beta

    # 3. Step primal iterate z_{t+1} (decoupled WD applied to z) and update average x_{t+1}
    if wd != 0.0:
        z.mul_(1.0 - lr * wd)
    z.addcdiv_(grad, denom, value=-lr)
    x_next = x.mul(1.0 - ckp1).add_(z, alpha=ckp1)

    # 4. Set model params to next train iterate: y_{t+1} = (1 - beta) * z_{t+1} + beta * x_{t+1}
    y.copy_(x_next.mul(beta).add_(z, alpha=1.0 - beta))
    return weight_sum_new
# Usage rule: call optimizer.eval() to swap y -> x before validation/checkpointing,
# and optimizer.train() to restore y before resuming training!
```

## Hyperparameter Knobs & Safe Defaults

- **Higher peak LR (`1.5×–3×` AdamW cosine peak):** Schedule-Free uses a slightly higher constant peak LR (with linear warmup) because iterate averaging inherently damps high-frequency step noise.
- **`beta` (interpolation factor):** `0.9` to `0.95` (replaces Adam's `beta1`).
- **Critical mode-switch bug:** Forgetting to call `optimizer.eval()` before validation evaluates `y_t` instead of `x_t`—making validation loss look artificially bad!

## 100-Step Smoke Test

- Verify `val_loss(optimizer.eval())` is strictly lower than `val_loss(optimizer.train())` after step 500; if they are identical, the parameter swap hook is broken!

## Tradeoffs, Failure Modes & Scale Behavior

- **Memory footprint:** Identical to AdamW (replaces `m` buffer with `z` buffer).
- **Schedule-Free vs `wsd-schedule` / `checkpoint-averaging-wsm` at `10B+` scale:** At very long LLM horizons (`>1T` tokens) where data distribution shifts mid-run (`mid-training-annealing-cooldown`), unweighted averaging over the entire past history `1..t` lags behind the new annealing distribution! In those runs, `wsd-schedule` or windowed `checkpoint-averaging-wsm` outperforms unbounded Schedule-Free unless polynomial/windowed `c_t` weighting is used.
