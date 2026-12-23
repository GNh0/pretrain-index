---
id: lasp-linear-attention-sequence-parallelism
name: "LASP / LASP+ / LASP-2: Linear Attention Sequence Parallelism"
hardware_backends: [cuda-ampere-ada]
category: parallelism-communication
modalities:
  - text
  - multimodal
  - modality-agnostic
era: 2024
summary: "Exploits the right-product associativity of linear attention (Q(K^T V)) so context-parallel ranks communicate only a fixed-size recurrent state matrix (O(d_k * d_v), independent of sequence length L) instead of passing K/V activation blocks. Evolves from point-to-point ring passing (LASP) to varlen-ring hybrid overlap (LASP+ in MiniMax-01) and a single AllGather collective (LASP-2 / LASP-2H)."
optimizes:
  - systems-throughput
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - LASP
  - LASP+
  - LASP-2
  - LASP-2H
  - Linear Attention Sequence Parallelism
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: distributed-kernel
symptoms_addressed:
  - oom-activation-memory
  - long-context-degradation
  - low-mfu
edges:
  requires:
    - lightning-attention-linear
  synergizes_with:
    - context-parallelism-ring-ulysses
    - global-router-token-drop-mitigation
    - gated-deltanet-linear-attention
  conflicts_with: []
  evolved_from:
    - context-parallelism-ring-ulysses
observations:
  - source_label: "LASP: Linear Attention Sequence Parallelism (Sun et al., 2024)"
    date: "2024-04"
    scale:
      seq_len: 1048576
      precision: "bf16"
    outcome: positive
    metric: "communication_complexity"
    delta: "Communicated only the fixed-size recurrent KV state matrix (independent of sequence length L) via P2P ring passing with fused intra-chunk/inter-chunk kernels and state caching"
    notes: "First sequence-parallel formulation tailored specifically for right-product linear attention rather than softmax K/V block passing."
    source_url: "https://arxiv.org/abs/2404.02882"
    locator: "Abstract & Section 3"
  - source_label: "MiniMax-01 Technical Report (LASP+ production deployment)"
    date: "2025-01"
    scale:
      params_total: "456B"
      params_active: "45.9B"
      tokens: "11.4T"
      seq_len: 1048576
      precision: "bf16"
    outcome: positive
    metric: "max_train_and_inference_context"
    delta: "Enabled 1M-token training (and 4M-token inference) on a 7:1 hybrid Lightning Attention + GQA 456B MoE by overlapping LASP+ with Varlen Ring Attention and Expert Tensor Parallelism (ETP)"
    notes: "Varlen Ring Attention avoids padding waste on packed causal variable-length documents across the 10 softmax GQA anchor layers while LASP+ handles the 70 linear attention layers."
    source_url: "https://arxiv.org/abs/2501.08313"
    locator: "Section 2-3 (Infrastructure & LASP+)"
  - source_label: "LASP-2 & LASP-2H (Sun et al., 2025)"
    date: "2025-02"
    scale:
      seq_len: 1048576
      precision: "bf16"
    outcome: positive
    metric: "collective_dependency_and_hybrid_support"
    delta: "Replaced sequential point-to-point ring dependencies with a single AllGather collective over sequence-length-independent intermediate states; LASP-2H extends the design to hybrid linear+softmax architectures"
    notes: "Removes the serial causal prefix hop latency across GPUs when CP degree grows large."
    source_url: "https://arxiv.org/abs/2502.07563"
    locator: "Abstract & Section 3"
assumptions:
  relies_on:
    - "Associative (right-product) linear attention recurrence or decay-gated matrix state where chunk states can be summed/propagated"
    - "Fused chunkwise linear attention kernels (e.g., Lightning Attention / Triton) so state materialization does not bottleneck HBM"
  why_it_stalled: "Standard softmax context parallelism (Ring Attention / Ulysses) communicates O(L*d/P) K/V or Q/K/V/O activations, which is unnecessary overhead for linear attention layers whose causal history compresses into a fixed O(d_k * d_v) state per head."
sources:
  - title: "Linear Attention Sequence Parallelism (LASP)"
    url: "https://arxiv.org/abs/2404.02882"
    kind: paper
  - title: "MiniMax-01: Scaling Foundation Models with Lightning Attention"
    url: "https://arxiv.org/abs/2501.08313"
    kind: paper
  - title: "LASP-2: Rethinking Sequence Parallelism for Linear Attention and Its Hybrid"
    url: "https://arxiv.org/abs/2502.07563"
    kind: paper
---

## Mechanism

In standard softmax attention, context parallelism (`context-parallelism-ring-ulysses`) must move `K` and `V` tensors of size `O(L_chunk * d)` across GPUs. Linear attention layers with associative decay `gamma` decompose each sequence chunk `c` held on rank `r` into two terms:

1. **Intra-chunk (local):** causal quadratic-within-chunk matmul `(Q_c K_c^T ⊙ M_decay) V_c`, computed entirely locally without communication.
2. **Inter-chunk (cross-rank):** right-product query against the decayed prefix state `S_{<c} = Σ_{j<c} decay(c-j) * (K_j^T V_j)`, yielding `Q_c S_{<c}`.

Because `S_c` has fixed shape `[H, d_k, d_v]` regardless of chunk length `L_chunk`, sequence-parallel communication cost becomes **invariant to sequence length `L`**:

- **LASP (2024):** Passes `S_c` sequentially around a P2P ring (`rank r → r+1`), updating and caching states for the backward pass (`dS` flows in reverse `r+1 → r`).
- **LASP+ (MiniMax-01, 2025):** Production co-design overlapping linear-layer state transfers with **Varlen Ring Attention** (on the sparse softmax anchor layers, avoiding padding waste on packed documents) and **Expert Tensor Parallelism (ETP)** All-to-All collectives.
- **LASP-2 / LASP-2H (2025):** Eliminates sequential ring wait steps by having every rank compute its local decayed chunk summary `KV_r` in parallel and run a **single `AllGather`** over `[CP, H, d_k, d_v]`, locally prefix-summing `S_{<r}` with decay factors. `LASP-2H` composes this seamlessly with hybrid softmax anchor layers.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.distributed as dist

def lasp2_linear_attn_chunk(
    q: torch.Tensor,      # [B, H, Lc, D]  local chunk queries (bf16)
    k: torch.Tensor,      # [B, H, Lc, D]  local chunk keys (bf16)
    v: torch.Tensor,      # [B, H, Lc, Dv] local chunk values (bf16)
    slope: torch.Tensor,  # [H] per-head decay rate lambda > 0 (fp32)
    cp_group: dist.ProcessGroup,
):
    """Conceptual LASP-2 forward: O(D * Dv) AllGather independent of chunk length Lc."""
    B, H, Lc, D = q.shape
    Dv = v.shape[-1]
    rank = dist.get_rank(cp_group)
    world = dist.get_world_size(cp_group)

    pos = torch.arange(Lc, device=q.device, dtype=torch.float32)  # [Lc]
    # Accumulate state in FP32 to prevent decay/sum underflow across 1M+ tokens
    k_dec = (k.float() * torch.exp(-slope[None, :, None, None] * (Lc - 1 - pos)[None, None, :, None]))
    local_kv = torch.matmul(k_dec.transpose(-1, -2), v.float())   # [B, H, D, Dv]

    # Single AllGather of sequence-length-independent state matrices
    gathered = [torch.empty_like(local_kv) for _ in range(world)]
    dist.all_gather(gathered, local_kv, group=cp_group)

    # Prefix-sum decayed states strictly before current rank
    chunk_decay = torch.exp(-slope * Lc).view(1, H, 1, 1)
    prefix_state = torch.zeros_like(local_kv)
    for j in range(rank):
        prefix_state = prefix_state * chunk_decay + gathered[j]

    # Inter-chunk contribution: Q_c @ prefix_state (decayed by position inside chunk)
    q_dec = q.float() * torch.exp(-slope[None, :, None, None] * (pos + 1)[None, None, :, None])
    out_inter = torch.matmul(q_dec, prefix_state)

    # Intra-chunk causal contribution (computed with fused Lightning kernel in production)
    diff = pos[:, None] - pos[None, :]
    mask = torch.where(diff >= 0, torch.exp(-slope[None, :, None, None] * diff.clamp(min=0)[None, None]), 0.0)
    out_intra = torch.matmul(torch.matmul(q.float(), k.float().transpose(-1, -2)) * mask, v.float())

    return (out_intra + out_inter).to(q.dtype)
```

## Hyperparameter Knobs & Safe Defaults

- **State precision:** Always accumulate `local_kv` and `prefix_state` in **FP32** (never BF16) to preserve exponential decay accuracy across hundreds of chunks at `256K–1M+` tokens.
- **Chunk alignment:** Use contiguous chunking (not Zig-Zag!) for linear layers so rank ordering matches causal time order; reserve Zig-Zag or Varlen Ring Attention strictly for the softmax anchor layers.
- **CP degree vs head dim:** LASP-2 shines when `Lc >> D` (e.g., `Lc >= 4K–16K` and `D = 128`), where `D * Dv` is orders of magnitude smaller than `Lc * D`.
- **Hybrid layer scheduling (`LASP-2H` / `LASP+`):** On 7:1 linear-to-softmax hybrids, overlap linear-layer state `AllGather` with local intra-chunk compute and run `Varlen Ring Attention` only on the 1-in-8 softmax blocks.

## 100-Step Smoke Test

- Compare `CP = 4` vs `CP = 1` on a deterministic `L = 8192` input (with random per-head decay slopes `slope > 0`) in FP32: forward outputs and gradients w.r.t. `Q, K, V` must match to `< 1e-4` relative error.
- Verify memory scaling: doubling `L` at constant `CP` and constant `Lc` per extra GPU must keep per-step collective byte count reported by NCCL **flat** (within 5%).
- Verify backward `AllGather` / `ReduceScatter` symmetry under document boundaries (resetting `prefix_state = 0` at `cu_seqlens` boundaries so state never leaks across packed documents).

## Tradeoffs, Failure Modes & Scale Behavior

- **Short sequences (`L <= 8K`):** Overhead of state materialization and `AllGather` launch outweighs savings; disable CP or rely on local fused kernels.
- **Packed document resets:** Naive LASP/LASP-2 leaks recurrent state across packed document boundaries unless per-chunk boundary flags zero out incoming prefix contributions when a document ends inside a rank.
- **Precision drift in decay factors:** Long chunks with very small `slope` or very large `slope * Lc` can underflow `exp(-slope * Lc)` in BF16/FP16; compute decay masks and prefix reductions in FP32 (log-space where needed for extreme decay).
- **Scale & architecture coupling:** MiniMax-01 proved LASP+ at `456B / 1M` context, though MiniMax-M2 (`arXiv:2605.26494`) later reverted to full GQA for agentic recall and serving-stack compatibility — LASP only pays off when the underlying model adopts associative linear/decay layers.
