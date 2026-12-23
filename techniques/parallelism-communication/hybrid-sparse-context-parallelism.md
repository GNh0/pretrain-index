---
id: hybrid-sparse-context-parallelism
name: Hybrid Sparse Attention Context Parallelism with Halo Exchange and Mirrored Indexer Balancing
category: parallelism-communication
secondary_categories: [attention-mechanisms]
modalities: [text]
era: 2026
summary: "Keep contiguous query shards, exchange short token halos and gather compressed entries pooled by their owners. Mirrored ranks share excess sparse indexer queries without redistributing the full sequence."
optimizes: [systems-throughput]
evidence_tier: T3_production_adopted
hardware_backends: [cuda-multi-node, cuda-hopper-blackwell]
scale_regimes: [frontier]
scaling_verdict: regime-dependent
blast_radius: distributed-kernel
step_overhead: low
symptoms_addressed: [low-mfu]
edges:
  requires: [compressed-hybrid-attention-csa-hca]
  synergizes_with: [document-packing-intra-doc-masking, flop-balanced-microbatch-packing]
  evolved_from: [context-parallelism-ring-ulysses, striped-attention-loongtrain-2d-cp]
observations:
  - source_label: INTELLECT-4 sparse attention trainer
    scale:
      hardware: "8 B200 GPUs per context group, within one NVLink node"
      seq_len: "256k packed tokens in RL"
    outcome: neutral
    metric: halo_rows_per_tensor
    delta: "127 rows suffice for the stated dependencies. Prime sent 255 rows to accommodate an extra HCA block in its pooling kernel."
    notes: "Production configuration. Figure 19 illustrates work redistribution without an isolated timing comparison."
    source_url: "https://www.primeintellect.ai/papers/intellect-4.pdf"
    locator: "Section 2.1.3, Parallelism (p. 8) and Appendix D, Figures 15–19 (pp. 38–39), especially Figure 17"
sources:
  - title: INTELLECT-4 Technical Report
    url: https://www.primeintellect.ai/papers/intellect-4.pdf
    kind: report
---

## Mechanism

DeepSeek-V4-Flash queries always read a 128-token causal window. After two window-only layers, 41 layers alternate compressed sparse attention (CSA) and heavily compressed attention (HCA). CSA pools each four-token block with its predecessor and selects up to 512 entries per query. HCA pools disjoint blocks of 128 and reads all eligible entries. Every window, block and candidate list respects packed document boundaries (Appendix D, Figures 15–16).

Striping can distribute a dense causal triangle evenly, but every separate stretch needs a halo. Prime follows DeepSeek-V4's two communication stages on **contiguous** shards and then balances the CSA indexer separately.

1. **Exchange neighbors.** Send the needed suffix of token KV and compressor projections, including gates. A window of width $w$ needs $w-1$ predecessors. A block can end on the first local row, and CSA also needs the entire preceding block. The logical bound is $H=\max(w-1,2m_{\mathrm{CSA}}-1,m_{\mathrm{HCA}}-1)$ rows.
2. **Pool once.** The rank holding a block's final token owns its entry. All-gather entries in sequence order, including the CSA indexer keys. Each rank retains its queries and gets the same global entry IDs. A single shared KV head makes replication economical. Backpropagate through the gather with a reduce-scatter to owners, then return halo contributions to the source ranks.
3. **Balance scoring.** The top-$k$ cap limits attention reads, but the CSA indexer still scores every eligible entry. Pair rank $r$ with $P-1-r$. The heavier partner sends a suffix of indexer queries to the lighter one, which already has the keys. Only the selected IDs need to come back. Attention stays on the original ranks.

## Minimal Clean-Room Pseudocode

The suffix choice below minimizes the pair's predicted load gap. `eligible` counts earlier entries in the same document per row. Both partners derive the split from shared packing metadata. The communication primitives preserve global positions and document IDs.

```python
def suffix_size(eligible, peer_load):
    gap = sum(eligible) - peer_load
    if gap <= 0:
        return 0
    best, rows = gap, 0
    for n, cost in enumerate(reversed(eligible), 1):
        gap -= 2 * cost
        if abs(gap) < best:
            best, rows = abs(gap), n
        if gap <= 0:
            break
    return rows

def compressed_layer(local, layout, rank, ranks, mode, w=128, csa=4, hca=128, k=512):
    halo = max(w - 1, 2 * csa - 1, hca - 1)
    context = prepend_halo(local, halo, layout)
    blocks = layout.complete_blocks_ending_on(rank, mode, csa, hca)
    owned = pool_within_documents(context, blocks, mode)
    entries = all_gather_in_order(owned)  # handle unequal entry counts
    if mode == "CSA":
        peer = ranks - 1 - rank
        costs = layout.eligible_counts(rank)
        n = suffix_size(costs, sum(layout.eligible_counts(peer)))
        cut = len(costs) - n
        q = local.index_queries
        extra = exchange(peer, q[cut:]) if peer != rank else []
        ids = causal_doc_topk(q[:cut], entries.index_keys, k)
        if peer != rank:
            remote = causal_doc_topk(extra, entries.index_keys, k)
            ids = concatenate(ids, exchange(peer, remote))
    else:
        ids = layout.all_prior_doc_entries(rank)
    return joint_attention(local.q, context.kv, w, entries.kv, ids, layout)
```

## Hyperparameter Knobs & Safe Defaults

Start with shards much longer than the physical halo. Include valid counts for variable-length exchanges. Match the compressor's actual read extent and mask padding. Use a common tie-break for equal indexer scores. Apply one joint normalization over local and selected keys.

## 100-Step Smoke Test

Compare with a single-rank reference using one long document, then packs with document resets and blocks straddling shard cuts. Verify each eligible block has one owner, every selection stays causal and in-document, and enabling pairing preserves IDs, outputs and gradients. Measure the busiest rank's scored pairs and elapsed indexer time separately.

## Tradeoffs, Failure Modes & Scale Behavior

Mirrored pair totals are nearly equal for one long document. Short documents reset the causal ramp, so either partner can be heavier. HCA retains its own imbalance. Short shards and large replicated entry sets can erase savings. Prime used intra-node context groups in a multi-node trainer. Cross-node context exchange needs separate measurement.
