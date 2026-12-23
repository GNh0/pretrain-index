---
id: on-grid-fp8-stochastic-rounding
name: On-Grid FP8/MXFP8 Stochastic Rounding for Continued Training and SFT
category: low-precision-training
modalities: [text]
era: 2026
summary: "Stochastically cast weights in the forward pass when continuing from an FP8 checkpoint. Track how much of the cumulative update a nearest cast would retain to decide when its lower off-grid noise becomes preferable."
optimizes: [stability]
evidence_tier: T2_single_ablation
hardware_backends: [cuda-hopper-blackwell]
scale_regimes: [large, frontier]
scaling_verdict: regime-dependent
blast_radius: local-module
step_overhead: low
edges:
  synergizes_with: [fp8-blockwise-training]
  evolved_from: [bf16-master-weights-stochastic-rounding, mxfp8-microscaling-pretraining]
observations:
  - source_label: INTELLECT-4 on-grid forward cast ablation
    scale:
      precision: "FP32 masters, BF16 intermediate, FP8 with power-of-two scales per 128×128 block"
      batch_tokens: "8.4M per step for DeepSeek-V4-Flash, 1M for Qwen3-30B-A3B"
    outcome: positive
    metric: relative_training_loss
    delta: "RTN peaked about 10% higher in steps 101–150 and remained about 4% higher at the end. References were SR for Flash and BF16 for on-grid Qwen, where SR tracked BF16."
    notes: "One run per configuration with Muon at 1e-5. The ablation used block FP8. Production SFT used MXFP8."
    source_url: "https://www.primeintellect.ai/papers/intellect-4.pdf"
    locator: "Appendix K.2, pp. 48–49, Training loss and Figure 22a–b"
  - source_label: Qwen3-30B-A3B starting-grid counterfactual
    scale:
      precision: "BF16 checkpoint, FP8 forward cast"
    outcome: mixed
    metric: excess_loss_vs_bf16
    delta: "Off grid, SR added roughly twice the loss of RTN above BF16, though the three absolute loss curves nearly coincided."
    notes: "On grid at step 50, 16% of BF16 moves survived SR versus 7% for RTN. SR retained the full update on average."
    source_url: "https://www.primeintellect.ai/papers/intellect-4.pdf"
    locator: "Appendix K.1–K.2, pp. 48–50, Figures 22c and 23b,d"
  - source_label: INTELLECT-4 SFT checkpoint replay
    scale:
      precision: "MXFP8 forward, BF16 backward"
    outcome: neutral
    metric: simulated_rtn_update_kept
    delta: "By step 3,600 a nearest cast retained almost the entire update on sampled rows from the FP8 release weights."
    notes: "SFT ran with SR throughout. Prime disabled it for RL to reduce trainer–sampler mismatch variance."
    source_url: "https://www.primeintellect.ai/papers/intellect-4.pdf"
    locator: "Appendix K.2, Figure 23c (p. 50), Section 2.1.3 (pp. 8–9) and Section 3.3, Table 5"
sources:
  - title: INTELLECT-4 Technical Report
    url: https://www.primeintellect.ai/papers/intellect-4.pdf
    kind: report
---

## Mechanism

Upcasting an FP8 checkpoint to FP32 preserves its location on the quantization grid. Consider an initial weight $W_{0,i}$ exactly representable under the forward scale. Let $b_i$ be the spacing to its neighbor in the direction of the cumulative update $\Delta_i$. Round-to-nearest (RTN) returns the starting weight whenever $|\Delta_i| < b_i/2$. In that interval **zero** of those changes reach the forward pass, even though the master keeps accumulating updates.

Stochastic rounding (SR) selects that neighbor with probability $|\Delta_i|/b_i$ while the weight stays in this bin. More generally, choosing the upper endpoint with probability equal to the fractional position $p_i$ gives $\mathbb{E}[Q(W)]=W$ for an in-range cast. With a BF16 intermediate this guarantee applies to the BF16 input. SR cannot recover motion lost in that first conversion.

### When the loss ordering reverses

Appendix K.1 expands the loss at the current weights with gradient $g$, Hessian $H$ and cast error $e$. The excess is approximately $g^\top e + e^\top H e/2$. Independent SR draws cancel the linear and cross terms in expectation, leaving a variance cost of $\sum_i H_{ii}p_i(1-p_i)b_i^2/2$.

- **On grid**, RTN has $e=-\Delta$ before any midpoint crossing. For $|\Delta_i|\ll b_i$ and moves aligned with the negative gradient, the leading SR minus RTN loss is approximately $\sum_i |\Delta_i|(H_{ii} b_i/2 - |g_i|)$. A coordinate favors SR when $|g_i| > H_{ii}b_i/2$. With positive curvature, the local quadratic minimum along that coordinate then lies more than half a bin away.
- **Off grid**, assume independent uniform bin positions, independent of gradient and curvature, with typically nonnegative diagonal curvature. Averaging squared error gives $b_i^2/12$ for RTN and $b_i^2/6$ for SR. Expected excess losses to second order are therefore $\sum_i H_{ii} b_i^2/24$ and $\sum_i H_{ii} b_i^2/12$, respectively. The predicted 2:1 ratio concerns **excess** loss only.

## Minimal Clean-Room Pseudocode

Use the sorted, distinct finite values of the target FP8 format as `grid`. Supply the actual positive scale for each block, including the shared microscale for MXFP8. This scalar reference returns the stored FP8 value before rescaling. A fused implementation can find adjacent values directly from the exponent and mantissa.

```python
from bisect import bisect_left

def forward_cast(weight, scale, grid, uniform):
    x = weight / scale
    if not grid[0] <= x <= grid[-1]:
        raise ValueError("check scale or nonfinite input")
    j = bisect_left(grid, x)
    if grid[j] == x:
        return x
    lo, hi = grid[j - 1], grid[j]
    return hi if uniform < (x - lo) / (hi - lo) else lo

def update_kept(initial, bf16, cast_initial, cast_now):
    # Flatten matching rows and dequantize both FP8 snapshots first.
    dot = norm2 = 0.0
    for start, w, q0, q in zip(initial, bf16, cast_initial, cast_now, strict=True):
        d = float(w) - float(start)
        dot += (float(q) - float(q0)) * d
        norm2 += d * d
    return dot / norm2 if norm2 else None
```

## Hyperparameter Knobs & Safe Defaults

Keep FP32 masters. Share the step seed across replicas as in Section 2.1.3 and key a fresh uniform draw in $[0,1)$ by tensor and global element index. Reuse that draw during recomputation. Check grid alignment separately for each tensor and layout. Native MXFP8 requires Blackwell support within the CUDA family.

## 100-Step Smoke Test

Log $\sum_i \Delta_{\mathrm{FP8},i}\Delta_{\mathrm{BF16},i}/\sum_i \Delta_{\mathrm{BF16},i}^2$ by weight group against the initial checkpoint. Skip zero denominators. On the same sampled rows compare SR with a shadow RTN cast. Check replica agreement and average over many weights. SR should track one even when few moves survive. RTN should start near zero for sub-half-bin moves on the original grid. Track BF16 loss on a matched batch as a separate check.

## Tradeoffs, Failure Modes & Scale Behavior

Clipping breaks unbiasedness. Changing scales can move the grid, and a single noisy projection can exceed one. Recheck loss when RTN consistently retains nearly the full update before switching. Prime switched at its SFT endpoint of step 3,600. The crossover depends on the checkpoint and update sizes. Figure 23a also shows why pooling originally BF16 and FP8 tensors can hide the effect. Evidence covers continued training of large MoEs. A random initialization need not have this transient.
