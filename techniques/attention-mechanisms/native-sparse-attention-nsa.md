---
id: native-sparse-attention-nsa
name: Native Sparse Attention (NSA — Hardware-Aligned Trainable 3-Branch Sparsity)
hardware_backends: [cuda-ampere-ada]
category: attention-mechanisms
modalities:
  - text
  - multimodal
era: 2025
summary: "Replaces full quadratic attention during pre-training from scratch with three parallel gated branches—coarse block compression, dynamic top-n fine-grained block selection, and a local sliding window—aligned to GPU GQA tile shapes to beat full attention on 64K tasks at massive speedups."
optimizes:
  - systems-throughput
  - downstream-inference
  - sample-efficiency
evidence_tier: T2_single_ablation
aliases:
  - NSA
  - DeepSeek NSA
  - Trainable Sparse Attention
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
  - long-context-degradation
  - oom-activation-memory
edges:
  requires:
    - grouped-query-attention
  synergizes_with:
    - sliding-window-and-hybrid-local-global-attention
    - rope-and-context-extension
  conflicts_with: []
  evolved_from:
    - sliding-window-and-hybrid-local-global-attention
observations:
  - source_label: "Native Sparse Attention (Yuan et al., DeepSeek-AI, ACL 2025 Best Paper)"
    date: "2025-02"
    scale:
      params_total: "27B MoE (3B active)"
      tokens: "260B pre-training + 64K long-context"
      seq_len: 65536
      precision: "bf16"
    outcome: positive
    metric: "accuracy_and_64k_kernel_speedup"
    delta: "Matched or outperformed full softmax attention across general, reasoning, and 64K needle-in-a-haystack benchmarks while delivering up to 9x forward, 6x backward, and 11.6x decode attention speedups at 64K context"
    notes: "Ablations proved ALL three parallel branches (compression + selection + sliding window) are required; dropping any one branch degraded retrieval or local syntax."
    source_url: "https://doi.org/10.18653/v1/2025.acl-long.1126"
    locator: "Section 3-5, Table 1-3, Figure 4"
sources:
  - title: "Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention"
    url: "https://doi.org/10.18653/v1/2025.acl-long.1126"
    kind: paper
---

## Mechanism

Post-hoc inference-only KV eviction methods degrade quality because the model was never trained to operate sparsely; meanwhile, naive unstructured token-level sparse attention suffers terrible GPU memory fragmentation and runs *slower* than FlashAttention!

**DeepSeek Native Sparse Attention (NSA)** co-designs trainable sparsity directly with GPU Tensor Core block shapes by fusing **three parallel attention branches** via learned per-head gates `g_c, g_s, g_w ∈ (0, 1)`:
1. **Coarse Compression Branch (`o_cmp`):** Compresses overlapping historical token blocks (size `l = 32`, stride `d = 16`) via a tiny learnable MLP + intra-block position encoding into compact summary KV blocks for global gist attention.
2. **Fine-Grained Block Selection Branch (`o_slc`):** Reuses the compression attention scores to dynamically pick the **top-`n` highest-scoring contiguous blocks** (e.g., `n = 16` blocks of size `l' = 64`) and runs exact dense blockwise FlashAttention over them! **Hardware alignment trick:** Share the selected block indices across **all `G` Query heads inside a GQA group** so every KV block loaded into SRAM achieves high Tensor Core arithmetic intensity!
3. **Sliding Window Branch (`o_win`):** Exact local attention over the most recent `w = 512` tokens so the compression/selection paths aren't polluted by trivial local syntax.

## Minimal Clean-Room Pseudocode

```python
# Conceptual 3-branch gated NSA fusion (requires custom Triton/CUDA block-sparse kernel for real speedups)
def nsa_combine(o_cmp, o_slc, o_win, gate_logits):
    # gate_logits: [B, S, H, 3] projected from hidden state x
    g = torch.sigmoid(gate_logits)
    return g[..., 0:1] * o_cmp + g[..., 1:2] * o_slc + g[..., 2:3] * o_win
```

## Hyperparameter Knobs & Safe Defaults

- **NSA validated geometry:** `l = 32` compression block, stride `d = 16`, selection block `l' = 64`, `top-n = 16` selected blocks (always forcing block 0 and the 2 nearest local blocks), sliding window `w = 512`.
- **GQA group sharing is mandatory for hardware speed:** All Query heads in a GQA group (`G >= 16`) must attend to the *same* selected KV blocks so the Triton kernel packs `G` queries against one fetched KV block on Tensor Cores!

## 100-Step Smoke Test

- Verify **end-to-end gradient flow** into the compression MLP and gate weights (`g_cmp, g_slc, g_win` should all maintain non-degenerate mass `> 0.05` across layers) and benchmark forward+backward wall-clock time at `S = 32K–64K` vs FlashAttention-2/3 to confirm real speedup (at `S <= 4K`, full FlashAttention is still faster!).

## Tradeoffs, Failure Modes & Scale Behavior

- Only delivers wall-clock training speedups at **long context (`S >= 16K–64K`)**; at short `4K` sequences, full FlashAttention-3 is simpler and faster.
- Requires specialized block-sparse Triton/CUDA backward kernels (non-trivial engineering blast radius compared to `sliding-window-and-hybrid-local-global-attention`).
- **Evidence caveat:** Controlled public results come from a single lab's 27B-A3B MoE run (260B tokens); DeepSeek subsequently superseded NSA with `deepseek-sparse-attention-dsa` and `compressed-hybrid-attention-csa-hca` in later frontier generations.
