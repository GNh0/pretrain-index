---
id: indexcache-cross-layer-sparse-index-reuse
name: "IndexCache (Cross-Layer Sparse Attention Index Reuse)"
hardware_backends: [cuda-hopper-blackwell]
category: attention-mechanisms
modalities:
  - text
era: 2026
summary: "Exploits high cross-layer overlap in DeepSeek Sparse Attention (DSA) top-k token selections by partitioning layers into Full layers (running their own lightning indexer) and Shared layers (reusing the nearest Full layer's indices), cutting 75% of indexer compute for up to 1.82x prefill and 1.48x decode speedups."
optimizes:
  - systems-throughput
  - compute-efficiency
  - downstream-inference
evidence_tier: T2_single_ablation
aliases:
  - IndexCache
  - IndexShare
  - Cross-Layer Index Reuse
secondary_categories:
  - memory-activation-kernels
scale_regimes:
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: local-module
symptoms_addressed:
  - low-mfu
  - long-context-degradation
edges:
  requires:
    - deepseek-sparse-attention-dsa
  synergizes_with:
    - compressed-hybrid-attention-csa-hca
    - cross-layer-kv-sharing-yoco-cla
  conflicts_with: []
  evolved_from:
    - deepseek-sparse-attention-dsa
observations:
  - source_label: "IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse (Bai et al., 2026)"
    date: "2026-03"
    scale:
      params_total: "30B DSA model (+ preliminary GLM-5 validation)"
      precision: "bf16"
    outcome: positive
    metric: "indexer_compute_and_speedup"
    delta: "Removed 75% of DSA lightning indexer computations with negligible quality degradation, achieving up to 1.82x prefill speedup and 1.48x decode speedup vs standard DSA"
    notes: "Supports both training-free greedy calibration search and training-aware multi-layer distillation loss; also adopted in GLM-5.2 (under README label 'IndexShare', citing arXiv:2603.12201) and conceptually related to CSA2 index reuse in DeepSeek-V4.1-Flash."
    source_url: "https://arxiv.org/abs/2603.12201"
    locator: "Abstract, submitted 2026-03-12 (GLM-5 preliminary results in Figure 1)"
assumptions:
  relies_on:
    - "Consecutive sparse-attention layers exhibit high Jaccard overlap in their lightning-indexer top-k token selections."
    - "Sharing *indices only* (while keeping each layer's own Q/K/V projections) avoids the larger quality loss of sharing full KV tensors across distant layers."
  why_it_stalled: "Standard DSA still executes an O(L^2) lightning indexer at every layer independently; IndexCache removes 75% of that redundant indexing overhead."
sources:
  - title: "IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse"
    url: "https://arxiv.org/abs/2603.12201"
    kind: paper
---

## Mechanism

DeepSeek Sparse Attention (`deepseek-sparse-attention-dsa`) shrinks core attention from $O(L^2)$ to $O(Lk)$ via a lightweight lightning indexer selecting the top-$k$ most relevant keys per query. However, the **lightning indexer itself still scales as $O(L^2)$** and runs independently at every layer—even though consecutive layers select nearly identical top-$k$ token sets.

**IndexCache** (also referenced as *IndexShare* in GLM-5.2 deployment notes) eliminates this redundancy by partitioning the network's attention layers into two static roles:

1. **`Full` layers (typically ~25% of layers):** Execute the lightning indexer and cache the resulting `[B, T, k]` top-$k$ token indices.
2. **`Shared` layers (remaining ~75%):** Skip the lightning indexer entirely and gather keys/values from their **own** layer's KV cache using the nearest producer `Full` layer's cached top-$k$ indices.

Two complementary configuration/optimization paths are provided:

- **Training-free IndexCache:** Runs a greedy calibration search selecting which layers stay `Full` by directly minimizing language-modeling loss on a calibration set—zero weight updates required.
- **Training-aware IndexCache:** Trains each retained `Full` indexer with a **multi-layer distillation loss** targeting the averaged attention distributions of all `Shared` layers it serves, allowing even simple uniform interleaved patterns (e.g., 1 `Full` every 4 layers) to match full per-layer indexing accuracy.

## Minimal Clean-Room Pseudocode

```python
import torch

def indexcache_forward_schedule(
    q_list: list[torch.Tensor],    # L tensors [B, H, T, D]
    k_list: list[torch.Tensor],    # L tensors [B, H_kv, T, D]
    v_list: list[torch.Tensor],    # L tensors [B, H_kv, T, D]
    full_layers: set[int],         # e.g., {0, 4, 8, ...} (every 4th layer)
    indexer_fn,                    # indexer_fn(layer_idx, q, k) -> topk_idx [B, T, K]
    sparse_attn_fn,                # sparse_attn_fn(q, k, v, topk_idx) -> out
) -> list[torch.Tensor]:
    """Cross-layer top-k index reuse (75% indexer reduction when stride=4)."""
    cached_idx = None
    outputs = []
    for l in range(len(q_list)):
        if l in full_layers or cached_idx is None:
            cached_idx = indexer_fn(l, q_list[l], k_list[l])
        # Each Shared layer keeps its own Q, K, V; only the top-k index tensor is reused
        outputs.append(sparse_attn_fn(q_list[l], k_list[l], v_list[l], cached_idx))
    return outputs
```

## Hyperparameter Knobs & Safe Defaults

- **Reuse ratio:** `1 Full : 3 Shared` (removing **75%** of indexer compute) is the validated Pareto sweet spot on a 30B DSA model; always include layer `0` (first sparse layer) as `Full`.
- **Retrofitting vs pre-training:** Use **greedy calibration search** when retrofitting an existing DSA checkpoint without retraining; use **uniform interleaving + multi-layer distillation loss** when pre-training or continuing pre-training from scratch.
- **Note on naming:** Zhipu/Z.ai's `GLM-5.2` README cites `arXiv:2603.12201` under the label `IndexShare`; the canonical arXiv paper title is **`IndexCache: Accelerating Sparse Attention via Cross-Layer Index Reuse`**.

## 100-Step Smoke Test

- Measure average **Jaccard overlap** between adjacent layers' lightning-indexer top-$k$ sets on a long validation prompt (`>= 32K`): confirm high redundancy before collapsing layers to `Shared`.
- Verify that `Shared` layers produce valid causal indices (no future token IDs `> t`) and that removing `75%` of indexers lowers end-to-end prefill latency measurably while keeping validation loss delta near zero.

## Tradeoffs, Failure Modes & Scale Behavior

- **Long-context crossover:** Speedups (`1.82×` prefill, `1.48×` decode at 30B DSA) depend on context length being long enough that the $O(L^2)$ lightning indexer accounts for a large share of attention time; at short contexts (`<= 4K`), overhead savings are modest.
- **Aggressive sharing:** Sharing one indexer across too many layers (or skipping multi-layer distillation when training from scratch) can degrade sharp multi-hop retrieval compared to `1:3` interleaving.
- **Orthogonal to KV sharing:** IndexCache reuses *sparse indices*, making it cleanly composable with `compressed-hybrid-attention-csa-hca` (`CSA2`) and `cross-layer-kv-sharing-yoco-cla`.
