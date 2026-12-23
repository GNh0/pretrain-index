---
id: smear-gate-embedding-mixing
name: "SmearGate (Learned 1-Token Forward Embedding Mixing)"
hardware_backends: [hardware-agnostic, cuda-hopper-blackwell]
category: tokenization
modalities:
  - text
  - multimodal
era: 2025
summary: "Applies a tiny gated blend of the previous token's embedding directly onto the current token embedding immediately after lookup (using the first 12-24 embedding dims and a learned scalar gate), offloading trivial t-1 local-lag copying from early Transformer attention heads for nearly zero FLOPs."
optimizes:
  - compute-efficiency
  - sample-efficiency
evidence_tier: T2_single_ablation
aliases:
  - SmearGate
  - Smear Embedding
  - Smear-MTP
scale_regimes:
  - tiny-speedrun
  - small-mid
scaling_verdict: untested-at-scale
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - slow-convergence
edges:
  requires: []
  synergizes_with:
    - partial-key-offset-1layer-induction
    - value-residual-learning
    - bigram-hash-sign-trick
    - document-packing-intra-doc-masking
  conflicts_with: []
  evolved_from:
    - bpe-and-vocab-scaling
observations:
  - source_label: "modded-nanogpt PR #130 (Record #34)"
    date: "2025-09"
    scale:
      params_total: "124M"
      precision: "bf16"
      hardware: "8xH100"
    outcome: positive
    metric: "steps_to_3_28_val_loss"
    delta: "-15 steps (152.7s WR, Record #34); author notes ~5 steps when controlling for prior WR's 3.2781 mean loss"
    notes: "Mixes the previous token's embedding into the current position right after wte using a small gate over the first 12 dims and a learned scalar lambda (~0.07 effective weight); later adopted in karpathy/nanochat."
    source_url: "https://github.com/KellerJordan/modded-nanogpt/pull/130"
    locator: "PR #130 description & benchmark log"
  - source_label: "karpathy/nanochat (gpt.py reference adoption)"
    date: "2025"
    scale:
      params_total: "tiny-speedrun / small-mid"
    outcome: positive
    metric: "architectural_adoption"
    delta: "Adopted in nanochat GPT model definition alongside residual/value-embedding speedrun upgrades"
    notes: "Clean standalone PyTorch reference implementation."
    source_url: "https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py"
    locator: "nanochat/gpt.py"
assumptions:
  relies_on:
    - "Causal autoregressive sequence order where position t can legally observe token t-1"
    - "Proper document-boundary masking when sequences are packed so the last token of document A never smears into token 0 of document B"
  why_it_stalled: "Practitioners assume early attention layers learn bigram/previous-token shifts cheaply on their own, overlooking how many entire attention heads get permanently consumed by static 1-token lag."
sources:
  - title: "modded-nanogpt PR #130: SmearGate"
    url: "https://github.com/KellerJordan/modded-nanogpt/pull/130"
    kind: pull_request
  - title: "karpathy/nanochat — gpt.py"
    url: "https://github.com/karpathy/nanochat/blob/master/nanochat/gpt.py"
    kind: repository
---

## Problem & Motivation

Mechanistic inspection of trained causal Transformers consistently reveals multiple Layer-0 attention heads dedicated almost exclusively to attending to the immediately preceding token (`t - 1`). Using full `O(T^2)` query-key-value projections and softmax attention purely to implement a fixed 1-token shift wastes scarce attention-head capacity and forces Layer 1 to wait before forming induction or bigram representations.

**SmearGate** performs a tiny, content-adaptive 1-token embedding mix right after the token embedding table (`wte`), giving every position immediate gated access to `x_{t-1}` so early attention heads can focus on richer long-range matching.

## Mechanism & Clean-Room Architecture

Given token embeddings `x` of shape `[B, T, d]` (immediately after `wte` and optional input norm):

1. Compute a lightweight scalar gate per position from a narrow slice of the current embedding (e.g., the first `k = 12..24` channels): `g_t = smear_lambda * sigmoid(x[:, :, :k] @ w_gate)`.
2. Shift `x` right by one position (`x_prev[:, 1:] = x[:, :-1]`, zeroed at sequence start or document boundaries!).
3. Add `g_t * x_prev` back into `x` before feeding into Layer 0.

Because only `k + 1` extra parameters are added (a linear slice projection plus one scalar `smear_lambda`), parameter and FLOP overhead are negligible (`< 0.001%`).

```python
import torch
import torch.nn as nn

class SmearGate(nn.Module):
    def __init__(self, gate_dims: int = 24, init_lambda: float = 0.0):
        super().__init__()
        self.gate_dims = gate_dims
        self.gate_proj = nn.Linear(gate_dims, 1, bias=False)
        nn.init.zeros_(self.gate_proj.weight)
        self.smear_lambda = nn.Parameter(torch.tensor(init_lambda, dtype=torch.float32))

    def forward(self, x: torch.Tensor, doc_start_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, T, d]; doc_start_mask: optional bool [B, T], True at first token of each packed doc
        gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.gate_proj(x[:, :, : self.gate_dims]))
        x_prev = torch.zeros_like(x)
        x_prev[:, 1:, :] = x[:, :-1, :]
        if doc_start_mask is not None:
            # Critical for packed sequences: zero out cross-document bleed!
            x_prev = x_prev.masked_fill(doc_start_mask.unsqueeze(-1), 0.0)
        return x + gate * x_prev
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Cross-document leakage in packed batches:** The single biggest silent bug with SmearGate is forgetting to zero `x_prev` at document boundaries (`<bos>` / `cu_seqlens` starts) in packed pre-training. Without `doc_start_mask`, the final token of document `A` leaks directly into token `0` of document `B`, violating intra-document isolation (`document-packing-intra-doc-masking`).
- **Context parallelism (CP) / sequence parallelism (SP) halo:** Under ring/CP sharding across GPUs, position `0` of rank `r`'s sequence chunk needs token `T_chunk - 1` from rank `r - 1`—a single 1-token halo exchange per step. Forgetting it silently breaks parity with single-GPU runs.
- **Weight decay & precision:** Keep `smear_lambda` in FP32 and exempt both `smear_lambda` and `gate_proj` from weight decay so the gate doesn't collapse toward zero.
- **Leading-channel bias:** Using only `x[:, :, :24]` works well when embedding dimensions are isotropic (standard random init + RMSNorm), and avoids paying a full `d`-dim matmul; if your model uses structured/ordered embedding slices (rare), sample fixed spread indices or use full `d` if `d` is small.
- **Untested at 10B+ frontier scale:** Empirical wins are strongly established at speedrun / small-mid scale (`modded-nanogpt` / `nanochat`); treat as a promising low-risk ablation on larger runs rather than a proven frontier law.

## Knobs & Hyperparameters

| Knob | Typical / Recommended Value | Sensitivity | Notes |
| --- | --- | --- | --- |
| `gate_dims` | `12 - 24` | Low | Leading embedding slice driving the content-dependent gate |
| `init_lambda` | `0.0` | Low | Guarantees exact step-0 equivalence to baseline model |
| `smear_lambda` dtype | `float32` (no WD) | Medium | Prevents BF16 underflow / stagnation on tiny scalar updates |
| `doc_start_mask` | Enabled for all packed runs | High | Mandatory to stop cross-document leakage |

## 100-Step Smoke Test

- Verify step-0 forward output matches the baseline model to numerical tolerance when `init_lambda = 0.0`.
- Test packed-sequence isolation: mutate the last token of document A inside a packed batch and assert logits for document B remain **strictly unchanged**.
- Log `smear_lambda` and mean `sigmoid(gate)` over the first 100–500 steps; confirm the gate smoothly departs from `0` without exploding.

## When NOT to Use

- Bidirectional masked language models or encoder stacks unless the shift is explicitly adapted (or masked positions are zeroed carefully so future/masked tokens never leak).
- Architectures that already fuse causal short-depthwise convolutions (`Conv1d(k=2..4)`) directly over embeddings, which strictly generalize a 1-token gated smear.
