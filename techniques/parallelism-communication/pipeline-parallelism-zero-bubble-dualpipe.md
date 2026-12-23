---
id: pipeline-parallelism-zero-bubble-dualpipe
name: Zero-Bubble Pipeline Parallelism & Bidirectional DualPipe / DualPipeV
hardware_backends: [cuda-multi-node]
category: parallelism-communication
modalities:
  - modality-agnostic
era: 2024
summary: "Splits backward passes into input-gradient (B) and weight-gradient (W) stages (Zero-Bubble) and feeds micro-batches bidirectionally from both ends (DualPipe / DualPipeV) to eliminate pipeline idle bubbles and fully overlap MoE All-to-All communication."
optimizes:
  - systems-throughput
evidence_tier: T1_replicated_ablation
aliases:
  - Zero-Bubble PP
  - ZB1P
  - ZBV
  - DualPipe
  - DualPipeV
scale_regimes:
  - large
  - frontier
scaling_verdict: large-scale-only
trades_off: []
blast_radius: distributed-kernel
symptoms_addressed:
  - low-mfu
edges:
  requires: []
  synergizes_with:
    - expert-parallelism-deepep
    - fp8-blockwise-training
    - zero-fsdp-sharding
  conflicts_with:
    - pipeline-parallelism-1f1b-interleaved
  evolved_from:
    - pipeline-parallelism-1f1b-interleaved
observations:
  - source_label: "Zero Bubble Pipeline Parallelism (Qi et al., Sea AI Lab, ICLR 2024)"
    date: "2024-01"
    scale:
      params_total: "1.5B-28.3B (up to 32 A100 GPUs)"
      precision: "bf16"
    outcome: positive
    metric: "throughput_and_bubble_ratio"
    delta: "Drove pipeline bubble ratio near 0% under synchronous semantics (up to 23%-31% higher throughput than 1F1B at equal activation memory)"
    notes: "Decouples backward into B (dL/dx, critical path) and W (dL/dW, schedulable into idle slots) and moves global grad-norm/NaN barrier to post-step validation with rollback."
    source_url: "https://arxiv.org/abs/2401.10241"
    locator: "Section 3-5, Table 1-2"
  - source_label: "DeepSeek-V3 Technical Report (DualPipe)"
    date: "2024-12"
    scale:
      params_total: "671B MoE (2,048 H800 GPUs, PP=16, EP=64)"
      tokens: "14.8T"
      precision: "fp8"
    outcome: positive
    metric: "pipeline_bubble_and_comm_overlap"
    delta: "Cut PP bubble to (PP/2 - 1)(F&B + B - 3W) while hiding nearly 100% of cross-node 64-way MoE All-to-All dispatch/combine latency inside bidirectional F+B chunks"
    notes: "DualPipe stores 2x model parameters per PP rank; Sea AI Lab's follow-up cut-in-half V-schedule (DualPipeV, merged into deepseek-ai/DualPipe) recovers the same overlap with 1x parameter storage."
    source_url: "https://arxiv.org/abs/2412.19437"
    locator: "Section 3.2.1, Figure 4-5, Table 2"
sources:
  - title: "Zero Bubble Pipeline Parallelism"
    url: "https://arxiv.org/abs/2401.10241"
    kind: paper
  - title: "DeepSeek-V3 Technical Report"
    url: "https://arxiv.org/abs/2412.19437"
    kind: report
  - title: "DeepSeek DualPipe Repository"
    url: "https://github.com/deepseek-ai/DualPipe"
    kind: repository
---

## Mechanism

Classic 1F1B Pipeline Parallelism treats the entire backward pass `B+W` as an atomic block, leaving `(PP - 1)` idle bubble slots at the start and end of every step.

1. **Zero-Bubble (B/W Split):** Computing input gradients `B = dL/dX` is strictly required immediately to unblock the upstream stage, whereas weight gradients `W = dL/dW` only need to finish before the local optimizer step. Splitting `B` and `W` lets the scheduler pack `W` into every idle pipeline bubble!
2. **DualPipe (Bidirectional MoE Overlap):** Feeds two mirrored micro-batch streams simultaneously from stage `0 -> PP-1` and `PP-1 -> 0`. Inside every steady-state cell, each GPU executes a paired `(Forward_chunk, Backward_chunk)` where attention/MLP compute of one micro-batch overlaps with the `All-to-All` MoE dispatch/combine and P2P sends of the other!
3. **DualPipeV ("Cut-in-Half"):** Folds DualPipe's symmetric halves into a V-shaped virtual stage mapping, preserving bidirectional overlap while eliminating DualPipe's `2×` parameter memory penalty.

## Minimal Clean-Room Pseudocode

```python
# Key primitive enabling Zero-Bubble / DualPipe: deferring Wgrad (dL/dW) execution
class DeferredWGradLinear(torch.autograd.Function):
    @staticmethod
    def backward(ctx, grad_out):
        x, w = ctx.saved_tensors
        grad_x = grad_out @ w  # B: run immediately to unblock upstream PP stage
        # Queue W = grad_out.T @ x into a FIFO queue executed later inside pipeline bubbles
        ctx.wgrad_queue.append(lambda: w.main_grad.add_(grad_out.reshape(-1, grad_out.size(-1)).T @ x.reshape(-1, x.size(-1))))
        return grad_x, None
```

## Hyperparameter Knobs & Safe Defaults

- **Micro-batch count `M`:** Must satisfy `M >= 2 * PP` (DualPipe requires even `M >= 2 * PP`) to keep the steady-state pipeline saturated.
- **Activation memory budget:** Because `W` is deferred, input activations `x` stay alive slightly longer until their queued `W` runs; pair with `selective-activation-checkpointing` to cap peak HBM.

## 100-Step Smoke Test

- Verify exact bit-for-bit (or `<1e-4` FP32) gradient parity between `PP=1` and `PP=4` DualPipe/ZB on a 4-layer toy model before launching multi-node runs, and inspect a Chrome trace (`torch.profiler`) to confirm NCCL `All-to-All` streams overlap >85% with compute GEMMs.

## Tradeoffs, Failure Modes & Scale Behavior

- **Only worth the complexity above `~30B–100B+` or multi-node MoE:** Below ~16B dense models, FSDP2 + TP inside 1–8 nodes is far simpler and equally fast.
- **Architectural coupling:** Long-range cross-layer shortcuts (like naive `value-residual-learning` `V_1 -> V_L` or U-Net skips across stages) violate PP stage locality and add P2P traffic unless restricted within stages.
