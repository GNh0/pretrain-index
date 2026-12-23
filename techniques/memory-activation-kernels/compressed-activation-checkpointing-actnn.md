---
id: compressed-activation-checkpointing-actnn
name: "Quantized & Compressed Activation Checkpointing (ActNN & GACT)"
hardware_backends: [cuda-ampere-ada]
category: memory-activation-kernels
modalities:
  - modality-agnostic
era: 2021
summary: "Replaces full BF16 saved activation storage—or the ~33% extra FLOPs of activation recomputation—by stochastically quantizing saved forward activations to 2-bit/4-bit integers with per-group scaling (ActNN, architecture-agnostic GACT) and dequantizing on the fly during backward."
optimizes:
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - ActNN
  - GACT
  - Activation Compressed Training
  - 2-bit Saved Activations
scale_regimes:
  - small-mid
  - large
scaling_verdict: regime-dependent
trades_off:
  - sample-efficiency
  - stability
blast_radius: distributed-kernel
symptoms_addressed:
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - selective-activation-checkpointing
    - quantized-optimizer-states-8bit
  conflicts_with:
    - fp8-blockwise-training
  evolved_from: []
observations:
  - source_label: "ActNN (Chen et al., UC Berkeley, ICML 2021)"
    date: "2021-04"
    scale:
      params_total: "ResNet / Vision CNNs (single-GPU & multi-GPU)"
      precision: "fp32/fp16 + 2-bit saved activations"
    outcome: positive
    metric: "activation_memory_reduction"
    delta: "Compressed saved activations to 2-bit with per-group quantization and mixed-precision bit allocation, slashing activation memory footprint drastically with negligible accuracy loss and minimal compute overhead vs full recompute"
    notes: "Unbiased stochastic rounding keeps backward gradients unbiased in expectation."
    source_url: "https://arxiv.org/abs/2104.14129"
    locator: "Section 3-5, Table 1-3"
  - source_label: "GACT (Liu et al., UC Berkeley, ICML 2022)"
    date: "2022-06"
    scale:
      params_total: "ResNet, BERT, Swin, GNNs, generic PyTorch graphs"
      precision: "fp16/fp32 + 4-bit/2-bit saved tensors"
    outcome: positive
    metric: "architecture_agnostic_memory_savings"
    delta: "Intercepted saved autograd tensors via PyTorch saved_tensors_hooks to apply quantization generically across Transformers and GNNs without rewriting layers"
    notes: "Dynamic bit allocation preserves precision on high-variance sensitivity layers automatically."
    source_url: "https://arxiv.org/abs/2206.11357"
    locator: "Section 3-5, Experiments"
  - source_label: "COAT (Xi et al., NVIDIA / Tsinghua, 2024)"
    date: "2024-10"
    scale:
      params_total: "Llama 7B-class FP8 pre-training & fine-tuning"
      precision: "fp8 + dynamic-range expansion"
    outcome: positive
    metric: "fp8_activation_compression"
    delta: "Extended compressed activation storage directly into native FP8 buffers with dynamic-range expansion alongside FP8 optimizer states, matching BF16 loss while markedly cutting HBM"
    notes: "See dedicated entry coat-fp8-optimizer-activation-compression for COAT's full FP8 optimizer+activation co-design."
    source_url: "https://arxiv.org/abs/2410.19313"
    locator: "Section 3-4, Table 1-2"
assumptions:
  relies_on:
    - "Unbiased stochastic rounding during forward quantization so backward weight gradients stay unbiased"
    - "Small per-group quantization block sizes (e.g., 64-256 elements) to isolate local outliers"
    - "HBM-bound regime where avoiding recomputation FLOPs outweighs quantize/dequantize kernel overhead"
  why_it_stalled: "On modern Transformer pre-training stacks, extreme activation outliers (massive activations) blow up 2-bit/4-bit group ranges and degrade gradient variance, while fast Tensor Cores make selective recomputation or native FP8 activation retention (COAT) cleaner and faster than custom 2-bit unpack kernels."
sources:
  - title: "ActNN: Reducing Training Memory Footprint via 2-Bit Activation Compressed Training"
    url: "https://arxiv.org/abs/2104.14129"
    kind: paper
  - title: "GACT: Activation Compressed Training for Generic Network Architectures"
    url: "https://arxiv.org/abs/2206.11357"
    kind: paper
  - title: "COAT: Compressing Optimizer states and Activation for Memory-Efficient FP8 Training"
    url: "https://arxiv.org/abs/2410.19313"
    kind: paper
---

## Problem & Motivation

Between keeping full BF16 activations (fast, massive HBM) and **activation checkpointing** (low HBM, **~+33% extra FLOPs** to re-run forward), there is a third point on the Pareto frontier: **lossy compression of saved activations**. Forward matmul outputs (`x` saved for `dW = dY^T @ x`) and nonlinear inputs only appear in the *backward* pass—meaning modest quantization noise does **not** corrupt the forward loss at all! If forward activations are compressed with **unbiased stochastic rounding**, the resulting weight gradient remains **unbiased in expectation**.

## Mechanism & Clean-Room Architecture

1. **Per-Group Quantization + Stochastic Rounding (ActNN):**
   - Partition each saved activation tensor `x` into small contiguous groups `g` of size `B` (e.g., `64` or `128`).
   - Record per-group `(min_g, scale_g)` in FP16/BF16, map values into `b`-bit integers `[0, 2^b - 1]` (`b = 2, 4, or 8`), and round stochastically: `q = floor(u + rand(0, 1))`.
   - Bit-pack 4 (`2-bit`) or 2 (`4-bit`) integers per byte for **4×–8× activation HBM reduction**.
   - During backward, dequantize right before computing `dW`/`dX` and discard immediately.
2. **Autograd Hook Interception (GACT):** Uses `torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook)` so *any* PyTorch module gets compressed saved tensors automatically without rewriting `Linear`/`LayerNorm` classes, while dynamically assigning higher bit-widths (`4/8-bit`) to layers with higher gradient-variance sensitivity.

```python
import torch

def pack_group_int4_stochastic(x: torch.Tensor, group_size: int = 128, bits: int = 4):
    """Conceptual unbiased per-group stochastic activation quantizer (bit-packed in CUDA/Triton)."""
    shape = x.shape
    flat = x.reshape(-1, group_size).float()
    qmax = (1 << bits) - 1

    x_min = flat.min(dim=-1, keepdim=True).values
    x_max = flat.max(dim=-1, keepdim=True).values
    scale = (x_max - x_min).clamp_min(1e-8) / qmax

    u = (flat - x_min) / scale
    # Stochastic rounding keeps E[dequant(q)] == x exactly!
    q = torch.floor(u + torch.rand_like(u)).clamp_(0, qmax).to(torch.uint8)
    return q, x_min.to(torch.bfloat16), scale.to(torch.bfloat16), shape, x.dtype

def unpack_group_int4(payload):
    q, x_min, scale, shape, dtype = payload
    x_hat = q.float() * scale.float() + x_min.float()
    return x_hat.reshape(shape).to(dtype)

# Context-manager integration (GACT pattern):
# with torch.autograd.graph.saved_tensors_hooks(pack_fn, unpack_fn):
#     out = model(inputs)
```

*(Note: production CUDA kernels bit-pack 2/4 integers into a single `uint8` byte and fuse RNG via Philox counter-based PRNG inside registers—without bit-packing, `uint8` tensors only save 2× vs BF16.)*

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Massive Outlier Amplification:** Heavy-tailed LLM activations (`massive-activations-outlier-kurtosis`, 10,000× median spikes) stretch `x_max - x_min` across the entire group, collapsing every normal coordinate in that group to 1 integer bucket under 2-bit quantization! Always keep **RMSNorm/LayerNorm inputs, attention softmaxes, and residual streams** in BF16/FP16 or use much smaller groups / `COAT` FP8 dynamic-range expansion.
- **Python `saved_tensors_hooks` Overhead:** Running un-fused PyTorch `pack`/`unpack` hooks on thousands of tiny intermediate tensors causes severe CPU dispatch slowdown. Filter hooks by `tensor.numel() >= min_size` and execute fused bit-pack kernels.
- **Deterministic Rounding Destroys Convergence:** Replacing stochastic rounding with round-to-nearest silently introduces systematic gradient bias across billions of tokens, causing training loss plateaus far above baseline!
- **Double-Counting When Combined With Recompute:** If a tensor is inside a `torch.utils.checkpoint` block, do **not** quantize activations that are already being discarded anyway; target *only* the retained non-recomputed tensors (e.g., Linear inputs that survive selective checkpointing).
- **Non-Bitwise Reproducibility:** On-the-fly stochastic RNG requires deterministic Philox seeds keyed by `(step, layer, tensor_id)` if reproducibility matters.

## Knobs & Hyperparameters

| Knob | Typical Range | Effect & Tuning Rule |
|---|---|---|
| `bits` | `4` (safe LLM) / `2` (CNNs/sensitivity-tuned) | Start at `4-bit` for Transformers; `2-bit` causes sharp gradient variance spikes on outliers. |
| `group_size` | `64 – 128` | Smaller groups isolate outliers better at slightly higher metadata overhead (`2×2B` per group). |
| `min_numel_to_compress` | `>= 65,536` | Skip tiny biases, 1D norm weights, and small tensors where scale metadata exceeds savings. |
| `skip_sensitive_ops` | Softmax, RMSNorm, Embeddings | Keep high-sensitivity tensors uncompressed in BF16/FP32. |
| `rounding_mode` | `stochastic` (mandatory) | Round-to-nearest biases gradients over long runs. |

## 100-Step Smoke Test

1. Compute the mean squared gradient error and **expected bias** `||E[g_quant] - g_exact||` over 32 random stochastic draws on step 1; confirm bias converges near `0` (`O(1/sqrt(32))`).
2. Compare 100-step loss curve against uncompressed BF16 baseline (same seed/data) and verify wall-clock step time **beats** full activation checkpointing—otherwise selective recompute wins!
3. Check peak HBM reduction (`torch.cuda.max_memory_allocated()`) confirms actual bit-packed savings.

## When NOT to Use

- Do **not** use 2-bit ActNN on frontier LLM pre-training with extreme outliers or unstable early FP8/FP4 dynamics—prefer `selective-activation-checkpointing` or `coat-fp8-optimizer-activation-compression` (native FP8 Tensor Core storage).
- Avoid if you lack fused CUDA/Triton bit-packing kernels; eager PyTorch `uint8` quantization is usually slower than recomputing BF16 activations on Hopper/Blackwell Tensor Cores.
