---
id: dynamic-yarn-window-warmup
name: "Dynamic YaRN Integrated Into Training Window-Size Warmup"
hardware_backends: [hardware-agnostic, cuda-hopper-blackwell]
category: positional-encoding
modalities:
  - text
  - modality-agnostic
era: 2025
summary: "Applies YaRN frequency interpolation and temperature scaling dynamically inside the pre-training loop synchronized with sliding-window-size warmup (rather than only as a post-hoc fine-tuning patch), preventing context-expansion phase shock as attention windows grow mid-training."
optimizes:
  - sample-efficiency
  - compute-efficiency
  - stability
evidence_tier: T2_single_ablation
aliases:
  - Dynamic YaRN
  - In-Training YaRN Warmup
  - Window-Synchronized YaRN
scale_regimes:
  - tiny-speedrun
  - small-mid
scaling_verdict: untested-at-scale
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - loss-spike
  - long-context-degradation
  - slow-convergence
edges:
  requires:
    - rope-and-context-extension
    - sliding-window-and-hybrid-local-global-attention
  synergizes_with:
    - sequence-length-curriculum
    - partial-rope-fractional-rotation
    - scalable-softmax-and-temp-scaling
  conflicts_with: []
  evolved_from:
    - rope-and-context-extension
observations:
  - source_label: "modded-nanogpt PR #122 (Record #31, ClassicLarry, 2025)"
    date: "2025-09"
    scale:
      params_total: "124M (GPT-2 speedrun)"
      tokens: "FineWeb (val_loss <= 3.28)"
      hardware: "8xH100"
    outcome: positive
    metric: "wall_clock_to_target_loss"
    delta: "Reached FineWeb 3.28 val_loss target in 159.3s wall-clock (Record #31) by applying YaRN dynamically whenever sliding-window size increased during training warmup and validation expansion"
    notes: "Synchronizes RoPE wavelength interpolation and attention temperature factor continuously with the active attention window instead of leaving fixed RoPE frequencies shocked by abrupt window jumps."
    source_url: "https://github.com/KellerJordan/modded-nanogpt/pull/122"
    locator: "PR #122 description and diff"
assumptions:
  relies_on:
    - "A sliding-window or sequence-length warmup schedule where effective attention span grows monotonically during training"
    - "Exact synchronization between training window size W(step) and validation window size W_val"
  why_it_stalled: "Proven inside the modded-nanogpt sliding-window speedrun (<500M); large frontier runs typically jump window size only once or twice during late-stage long-context mid-training using static ABF/YaRN checkpoints rather than continuously mutating inv_freq mid-step."
sources:
  - title: "modded-nanogpt PR #122: Dynamic YaRN during window-size warmup"
    url: "https://github.com/KellerJordan/modded-nanogpt/pull/122"
    kind: pull_request
---

## Problem & Motivation

YaRN (`rope-and-context-extension`) is conventionally treated strictly as a *post-hoc* patch applied once after pre-training finishes to stretch context length (e.g., `4K -> 32K`). However, many fast pre-training schedules **warm up the sliding-window attention span** (e.g., `W = 128 -> 256 -> 512 -> 1024 -> 2048`) to save early FLOPs and focus initial gradients on local syntax.

When `W` jumps upward during training with **fixed** RoPE frequencies, heads suddenly encounter out-of-distribution relative phase rotations in the lower-frequency channels they never saw during short-window steps, causing transient loss spikes and wasted adaptation steps. **Dynamic YaRN** updates the YaRN interpolation curve and attention scale directly whenever the active window `W(step)` expands.

## Mechanism & Clean-Room Architecture

Track a reference baseline window `W_prev` (or initial window `W_0`) and the current active window `W_cur`. Whenever `W_cur > W_prev`:
1. Compute the expansion ratio `s = W_cur / W_prev` (or progressive ramp from `W_0`).
2. Recompute per-pair `inv_freq` using YaRN's smooth linear ramp between unscaled high-frequency dimensions (`rotations > beta_fast`) and linearly interpolated low-frequency dimensions (`rotations < beta_slow`):
   `inv_freq_new = (1 - ramp) * (inv_freq / s) + ramp * inv_freq`
3. Update the YaRN attention scaling factor `mscale = 0.1 * log(s) + 1.0` applied to `Q` and `K` (equivalently multiplying pre-softmax logits by `attn_scale = mscale ** 2 = (0.1 * log(s) + 1.0)^2`, i.e., dividing logits by temperature `t = 1 / mscale^2`; coefficient `0.1–0.2` tuned per architecture) so attention entropy stays steady as the window widens.

Because `W` changes only a handful of times (or on block boundaries), recomputing the 1D `inv_freq` buffer adds zero steady-state training overhead.

```python
import math
import torch

class DynamicYaRN(torch.nn.Module):
    """Updates RoPE inv_freq and attention scale dynamically as sliding window W grows."""
    def __init__(self, d_rot: int, base_theta: float = 10000.0, init_window: int = 256,
                 beta_slow: float = 1.0, beta_fast: float = 32.0):
        super().__init__()
        self.d_rot = d_rot
        self.base_theta = base_theta
        self.init_window = init_window
        self.beta_slow = beta_slow
        self.beta_fast = beta_fast
        self.current_window = init_window
        self.mscale = 1.0
        self.attn_scale = 1.0  # logit multiplier = mscale ** 2 = 1 / t

        idx = torch.arange(0, d_rot, 2, dtype=torch.float32)
        base_inv = 1.0 / (base_theta ** (idx / d_rot))
        self.register_buffer("base_inv_freq", base_inv, persistent=False)
        self.register_buffer("inv_freq", base_inv.clone(), persistent=False)

    @torch.no_grad()
    def update_window(self, new_window: int) -> None:
        if new_window == self.current_window:
            return
        scale = max(new_window / self.init_window, 1.0)
        if scale == 1.0:
            self.inv_freq.copy_(self.base_inv_freq)
            self.mscale = 1.0
            self.attn_scale = 1.0
        else:
            # Wavelengths relative to init_window determine which dims interpolate vs stay sharp
            wavelengths = 2.0 * math.pi / self.base_inv_freq
            rotations = self.init_window / wavelengths
            ramp = ((rotations - self.beta_slow) / (self.beta_fast - self.beta_slow)).clamp(0.0, 1.0)
            new_inv = (1.0 - ramp) * (self.base_inv_freq / scale) + ramp * self.base_inv_freq
            self.inv_freq.copy_(new_inv)
            # YaRN Eq. 21: sqrt(1/t) = 0.1 * ln(s) + 1 scales Q/K (or cos/sin); logits scale by mscale**2
            self.mscale = 0.1 * math.log(scale) + 1.0
            self.attn_scale = self.mscale ** 2
        self.current_window = new_window
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Checkpoint resumption state bug:** If `inv_freq` is registered with `persistent=False`, resuming from a mid-training checkpoint silently resets `inv_freq` to `base_inv_freq` unless your training loop calls `update_window(window_schedule(step))` immediately after loading the checkpoint!
- **`torch.compile` recompilation trap:** Mutating Python floats like `self.attn_scale` inside a compiled graph triggers expensive graph recompiles at every window transition. Store `attn_scale` and `inv_freq` as fixed-shape GPU tensors and update them in-place with `.copy_()`.
- **Validation window mismatch:** Always call `update_window(val_window)` before running validation (and restore `train_window` right after!), otherwise validation at a longer window silently tests with unscaled training frequencies.
- **Avoid applying to pure short-window local layers if not expanded:** Only apply Dynamic YaRN to layers whose window actually grows.
- **FP32 `inv_freq`:** Never store `inv_freq` in BF16—progressive rescaling in low precision destroys low-frequency precision across multiple jumps.

## Knobs & Hyperparameters

| Knob | Typical Value | Range | Notes |
| --- | --- | --- | --- |
| `beta_slow` / `beta_fast` | `1.0` / `32.0` | `1.0` / `16.0–32.0` | Standard YaRN ramp cutoffs |
| `init_window` | Start of window warmup | e.g., `128–512` | Reference scale `s = W_cur / init_window` |
| `mscale` / `attn_scale` formula | `mscale = 0.1 * log(s) + 1.0` | `0.1–0.2` coeff | Apply `mscale` to `Q`/`K` (`cos/sin`), or `mscale ** 2` directly to pre-softmax logits |
| Update granularity | On window-step events | Matches schedule | Avoid per-step CPU-GPU syncs |

## 100-Step Smoke Test

1. **Zero-jump identity:** At `new_window == init_window`, verify `inv_freq == base_inv_freq` and `attn_scale == 1.0`.
2. **Smooth transition check:** Trigger a synthetic 2× window jump at step 50 and verify no abrupt loss spike > 0.05 relative to fixed-RoPE baseline.
3. **Resume parity:** Save checkpoint mid-warmup, reload, invoke `update_window(W(step))`, and verify identical forward logits.

## When NOT to Use

- Constant-window pre-training from step 0 with no sliding-window or sequence-length warmup schedule.
- Models using pure NoPE or ALiBi layers with no rotary phase spectrum to interpolate.
