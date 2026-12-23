---
id: flash-attention-4-blackwell
name: "FlashAttention-4 (Blackwell Async MMA, TMEM & CuTe-DSL Co-Design)"
hardware_backends: [cuda-hopper-blackwell]
category: memory-activation-kernels
modalities:
  - modality-agnostic
era: 2026
summary: "Re-architects exact tiled attention for NVIDIA Blackwell's asymmetric hardware scaling—where Tensor Core throughput outpaces shared-memory bandwidth and Special Function Units (SFUs)—via fully asynchronous UMMA pipelines, 2-CTA MMA with Tensor Memory (TMEM) to cut backward atomic/SMEM traffic, polynomial exp2 emulation with conditional rescaling, and Python CuTe-DSL kernels."
optimizes:
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - FlashAttention-4
  - FA4
  - Blackwell FlashAttention
  - CuTe-DSL Attention
scale_regimes:
  - tiny-speedrun
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
  - oom-activation-memory
  - long-context-degradation
edges:
  requires: []
  synergizes_with:
    - fused-transformer-block-kernels-liger
    - nvfp4-fp4-pretraining
    - mxfp8-microscaling-pretraining
  conflicts_with: []
  evolved_from:
    - flash-attention-training-backward
observations:
  - source_label: "FlashAttention-4 (Dao et al., 2026)"
    date: "2026-03"
    scale:
      params_total: "B200 / GB200 Blackwell attention benchmarks (fwd & bwd)"
      precision: "bf16/fp16/fp8"
    outcome: positive
    metric: "blackwell_attention_tflops_and_compile_time"
    delta: "Co-designed fully asynchronous UMMA/TMEM pipelines and polynomial exp2 emulation to break Blackwell SFU & shared-memory bottlenecks, delivering substantial speedups over FA3/cuDNN baselines alongside 20×-30× faster kernel compile times via CuTe-DSL"
    notes: "Uses 2-CTA MMA mode in backward to reduce shared-memory footprint and global atomic dQ traffic."
    source_url: "https://arxiv.org/abs/2603.05451"
    locator: "Section 3-5, Experiments"
  - source_label: "Tri Dao Research & FlashAttention Releases"
    date: "2026-03"
    scale:
      params_total: "Production Blackwell training stacks"
      precision: "bf16/fp8"
    outcome: positive
    metric: "hardware_adoption"
    delta: "Released as the canonical Blackwell successor to Hopper FlashAttention-3 for high-MFU long-context training"
    notes: "Targets sm_100 architecture exclusively; Hopper/Ampere continue using FA3/FA2."
    source_url: "https://tridao.me/"
    locator: "FlashAttention releases"
assumptions:
  relies_on:
    - "NVIDIA Blackwell GPUs (sm_100 / B200 / GB200) exposing Tensor Memory (TMEM), tcgen05 UMMA, and 2-CTA collective MMA"
    - "CuTe-DSL / CUTLASS 4 toolchain compatibility with installed PyTorch and CUDA runtime"
    - "Careful polynomial exp2 approximation error budget across extreme logit ranges and long sequences"
  why_it_stalled: "Hardware-locked to Blackwell sm_100 microarchitecture; requires numerical validation of software-emulated exp2 + conditional online-softmax rescaling under high logit variance or extreme contexts, and ecosystem tooling is younger than C++ CUTLASS FA2/FA3."
sources:
  - title: "FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling"
    url: "https://arxiv.org/abs/2603.05451"
    kind: paper
  - title: "Tri Dao Research & FlashAttention Releases"
    url: "https://tridao.me/"
    kind: docs
---

## Problem & Motivation

Between Hopper (`H100`) and Blackwell (`B200`/`GB200`), **Tensor Core FLOP/s doubled+ faster than shared-memory bandwidth and Special Function Units (`SFU`, which compute `ex2.approx`) scaled**. As a result, Hopper's FlashAttention-3 algorithm hits two new walls on Blackwell:
1. **SFU Bottleneck:** Computing exact hardware `exp2(x)` for every element in the online-softmax loop stalls Tensor Cores waiting on SFU pipelines!
2. **Backward Shared-Memory & Atomic Pressure:** Accumulating `dQ`, `dK`, `dV` across warps strains SMEM capacity and serializes global-memory atomic reductions on `dQ`.
3. **C++ Template Compile Times:** Heavily templated CUTLASS C++ kernels take minutes to compile per head-dim/dtype/mask specialization.

**FlashAttention-4 (FA4)** co-designs the attention algorithm and warp/CTA pipeline specifically for Blackwell's asymmetric compute-vs-SFU/SMEM ratio—written in Python-driven **CuTe-DSL**.

## Mechanism & Clean-Room Architecture

Four core architectural innovations define FA4:

1. **Fully Asynchronous `UMMA` + `TMEM` Pipelines:** Blackwell introduces **Tensor Memory (`TMEM`)**—dedicated register-like on-chip SRAM holding MMA accumulators without burning general registers—and async `tcgen05` `UMMA` instructions. FA4 decouples producer warps (TMA loads of `Q, K, V` + async `UMMA`) from softmax consumer warps via ping-pong buffering in `TMEM`, keeping Tensor Cores near 100% occupancy.
2. **Software-Emulated `exp2` via Polynomial Approximation (FMA Offload):** Because FMA ALU throughput vastly exceeds SFU throughput on Blackwell, FA4 computes a fraction of `exp2` evaluations using a short minimax polynomial via fused multiply-add (`fma`) instructions on regular CUDA cores—balancing SFU and FMA pipelines simultaneously!
3. **Conditional Online-Softmax Rescaling:** Instead of rescaling the running output accumulator `O_acc` on *every* KV tile when the running max `m_new` barely moves (`m_new - m_old < τ`), FA4 skips the expensive accumulator multiply (`O *= exp2(m_old - m_new)`) unless the max rises by a threshold `τ`, slashing non-matmul vector ops without hurting exactness.
4. **2-CTA MMA Mode in Backward + CuTe-DSL:** Two cooperating CTAs share `K`/`V` or `Q`/`dO` tiles across distributed shared memory (`DSMEM`) and reduce `dQ` in fewer global atomic transactions, while implementing the kernel in Python **CuTe-DSL** slashes JIT compilation time by **20×–30×**.

```python
def fa4_conditional_online_softmax_step(s_tile, m_prev, l_prev, o_acc, v_tile, tau: float = 0.0):
    """Conceptual FA4 conditional rescaling + FMA-friendly exp2 online softmax.

    Note: `s_tile` (and `m_prev`, `tau`) must already be pre-scaled by `(1 / sqrt(head_dim)) * log2(e)`
    so `exp2(s_tile - m_eff)` matches `exp((q @ k^T) / sqrt(head_dim) - m_eff_ln)`.
    """
    m_tile = s_tile.max(dim=-1, keepdim=True)
    m_new = torch.maximum(m_prev, m_tile)

    # Conditional rescaling: skip expensive O_acc *= alpha when running max stays within threshold tau
    # Note: when skipped, keep using m_prev as baseline until jump exceeds tau!
    need_rescale = (m_new - m_prev) > tau
    m_eff = torch.where(need_rescale, m_new, m_prev)

    # Hardware splits exp2 between SFU (ex2.approx) and FMA polynomial emulation for throughput balance
    p = torch.exp2(s_tile - m_eff)
    alpha = torch.where(need_rescale, torch.exp2(m_prev - m_eff), torch.ones_like(m_prev))

    l_new = alpha * l_prev + p.sum(dim=-1, keepdim=True)
    o_new = alpha * o_acc + p @ v_tile  # UMMA accumulates directly into Blackwell TMEM
    return m_eff, l_new, o_new
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Strict `sm_100` Dependence:** FA4 relies on hardware primitives (`TMEM`, `tcgen05` 2-CTA MMA) that physically do not exist on Hopper (`sm_90`) or Ampere (`sm_80`). Always dispatch dynamically by `torch.cuda.get_device_capability()`: FA2 on `sm_80`, FA3 on `sm_90`, FA4 on `sm_100`.
- **Numerical Drift with Aggressive `exp2` Emulation & `tau`:** High attention logits (before QK-Norm or softcapping) can trigger slight precision error in low-degree polynomial `exp2` approximations—especially when computing `logsumexp` differences in backward `dS = P * (dP - D)`. Verify `bwd` parity rigorously if your model lacks `qk-norm`.
- **Custom Mask Limitations:** Like FA3, FA4's peak speed targets causal, sliding-window, and varlen `cu_seqlens` masks. Arbitrary dense custom masks (e.g., complex multimodal prefix-block rules) should fall back to `flex-attention-and-regional-compile` unless compiled via CuTe-DSL epilogue hooks.
- **2-CTA Cluster Launch Constraints:** Cooperative 2-CTA backward kernels require even SM cluster availability and clean grid divisibility across sequence tiles; tiny short-sequence batches may see lower occupancy than 1-CTA kernels.
- **Backward Determinism:** Global `dQ` reduction via atomic adds remains nondeterministic across runs unless switched to a deterministic reduction buffer (`batch-invariant-deterministic-kernels`).

## Knobs & Hyperparameters

| Knob | Typical Range | Effect & Tuning Rule |
|---|---|---|
| `head_dim` | `64, 128, 256` | Best hardware alignment on `128`; odd head dims require padding. |
| `rescale_threshold` (`tau`) | `0.0 – 8.0` (log2 scale) | Higher `tau` skips more accumulator rescales; keep conservative (`0`–`4`) to prevent FP16/BF16 overflow on high logits. |
| `poly_exp2_fraction` | Kernel autotuned | Splits `exp2` load between SFU and FMA pipes per Blackwell SKU (`B200` vs `GB200`). |
| `deterministic_bwd` | `False` (speed) / `True` (debug) | Disables atomic `dQ` accumulation at modest backward latency cost. |
| `use_2cta_bwd` | `True` (`seq_len >= 1K`) | Halves redundant SMEM traffic on long sequences via DSMEM cluster cooperation. |

## 100-Step Smoke Test

1. Run numerical parity against FP32 reference SDPA on your exact `(B, H, S, D)` with `causal=True` and varlen `cu_seqlens`; check `max_abs_diff` and `rmse` for `O, dQ, dK, dV` (especially with extreme synthetic logits `±30`).
2. Benchmark forward + backward kernel latency and compile time against FA2/FA3 or cuDNN SDPA on B200/GB200.
3. Verify zero NaN/Inf across 100 full training steps with and without `qk-norm`.

## When NOT to Use

- Do **not** attempt to run FA4 on H100/H200 (`sm_90`) or A100 (`sm_80`)—use `flash-attention-training-backward` (FA3/FA2).
- Avoid if your research requires rapid iteration on exotic per-element score modifications (`score_mod`) every experiment—use `flex-attention-and-regional-compile` first, then port winning patterns to CuTe-DSL once frozen.
