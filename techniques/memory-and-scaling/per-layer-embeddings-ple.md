---
id: per-layer-embeddings-ple
name: Per-Layer Embeddings (PLE) with Offloaded Tables
hardware_backends: [hardware-agnostic, tpu]
category: memory-and-scaling
modalities:
  - text
  - multimodal
era: 2025
summary: "Replaces a single large input embedding lookup with separate, smaller per-layer token-enhancement embedding tables kept off active accelerator VRAM/RAM and streamed dynamically from host or flash storage per layer, cutting runtime accelerator memory dramatically."
optimizes:
  - downstream-inference
  - systems-throughput
evidence_tier: T3_production_adopted
aliases:
  - PLE
  - Gemma 3n Per-Layer Embeddings
secondary_categories:
  - tokenization
  - memory-activation-kernels
scale_regimes:
  - small-mid
scaling_verdict: regime-dependent
trades_off:
  - systems-throughput
blast_radius: local-module
symptoms_addressed:
  - oom-activation-memory
edges:
  requires: []
  synergizes_with:
    - nested-elastic-supernet-pretraining
    - zero-offload-infinity-cpu-nvme
    - engram-and-hashed-ngram-memory
    - embedding-untie-and-sparse-row-updates
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "Gemma 3n Official Model Documentation & Developer Guide"
    date: "2025"
    scale:
      params_total: "~5B-8B raw (~2B-4B effective)"
      precision: "bf16"
    outcome: positive
    metric: "effective_accelerator_memory_footprint"
    delta: "Decoupling PLE tables from active accelerator RAM allowed raw ~5B and ~8B multimodal models to execute on mobile/edge devices within E2B and E4B effective memory footprints"
    notes: "Paired with MatFormer nested FFN slicing (E2B nested in E4B) and Mix'n'Match extraction."
    source_url: "https://ai.google.dev/gemma/docs/gemma-3n"
    locator: "Model Architecture Overview"
  - source_label: "Introducing Gemma 3n (Google Developers Blog)"
    date: "2025"
    scale:
      params_total: "E2B / E4B effective"
      precision: "bf16"
    outcome: positive
    metric: "edge_deployment_memory"
    delta: "PLE parameters are cached separately on fast local/flash storage and fetched per token/layer instead of occupying resident GPU/TPU/NPU RAM"
    notes: "Provides high parametric knowledge capacity with constant sparse lookup cost per token."
    source_url: "https://developers.googleblog.com/en/introducing-gemma-3n"
    locator: "Architecture Highlights"
assumptions:
  relies_on:
    - "Fast host DRAM, unified memory, or NVMe/flash bandwidth and prefetching so per-layer sparse table gathers overlap with layer compute."
    - "Token IDs are known upfront at layer 0, making every layer's embedding gather deterministic and fully prefetchable."
  why_it_stalled: "Conventional LLMs pack all token-specific parameters into dense transformer layers or one massive input/output embedding table, forcing every parameter to stay resident in scarce accelerator HBM/SRAM."
sources:
  - title: "Gemma 3n Official Documentation"
    url: "https://ai.google.dev/gemma/docs/gemma-3n"
    kind: report
  - title: "Introducing Gemma 3n: The Developer Guide"
    url: "https://developers.googleblog.com/en/introducing-gemma-3n"
    kind: blog
---

## Mechanism

A standard Transformer reads the token embedding table **once** at layer 0, then forces its dense attention and FFN weights to carry all token-specific refinement across every subsequent layer. **Per-Layer Embeddings (PLE)** adds a dedicated, compact token-indexed embedding table `E_l in R^{V x d_ple}` to **each** Transformer layer `l` (often fused with a learned projection of the running residual state):

1. For input token IDs `ids` (`[B, T]`), look up the per-layer enhancement vectors `e_l = E_l[ids]` (`[B, T, d_ple]`).
2. Gate or combine `e_l` with the layer's hidden representation `h_l` (and project `d_ple -> d_model` via lightweight per-layer weights) as a residual signal entering or exiting layer `l`.
3. **Why it unlocks offloading:** Because `ids` are known **before layer 0 starts** (unlike dynamic MoE routing or conditional memory that depends on intermediate activations), every `E_l[ids]` gather is **100% deterministic**. Only the tiny subset of rows touched by the current sequence/batch needs to be streamed from CPU RAM or fast flash storage while layer `l-1` computes—keeping gigabytes of PLE tables completely out of active accelerator VRAM/SRAM.

## Minimal Clean-Room Pseudocode

```python
import torch
import torch.nn as nn

class PerLayerEmbeddingModule(nn.Module):
    def __init__(self, num_layers: int, vocab_size: int, d_ple: int, d_model: int):
        super().__init__()
        # In deployment/offload mode, store tables on pinned CPU RAM or mmap flash storage
        self.ple_tables = nn.ModuleList([
            nn.Embedding(vocab_size, d_ple) for _ in range(num_layers)
        ])
        self.input_proj = nn.Linear(d_model, d_ple, bias=False)
        self.out_projs = nn.ModuleList([
            nn.Linear(d_ple, d_model, bias=False) for _ in range(num_layers)
        ])
        self.norm = nn.RMSNorm(d_ple)

    def prefetch_layer(self, layer_idx: int, token_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
        # Deterministic lookup: can be executed asynchronously on a side stream before layer_idx
        return self.ple_tables[layer_idx](token_ids.to(self.ple_tables[layer_idx].weight.device)).to(
            device, non_blocking=True
        )

    def inject(self, layer_idx: int, h: torch.Tensor, ple_vec: torch.Tensor) -> torch.Tensor:
        # h: [B, T, d_model], ple_vec: [B, T, d_ple]
        gate = torch.nn.functional.gelu(self.input_proj(h))
        fused = self.norm(gate * ple_vec)
        return h + self.out_projs[layer_idx](fused)
```

## Hyperparameter Knobs & Safe Defaults

- **`d_ple` (per-layer embedding width):** Keep much narrower than `d_model` (e.g., `d_ple = 128–256`) so the total parameter count stays manageable on disk while giving sharp token-specific conditioning at every depth.
- **Weight decay on PLE tables:** Mirror standard sparse embedding hygiene—avoid heavy decoupled weight decay on rarely visited vocabulary rows (`0.0` WD or frequency-aware updates).
- **Prefetch queue depth:** Overlap `prefetch_layer(l + 1)` with compute of layer `l` on a dedicated DMA/copy stream; on mobile flash storage, batch-gather the entire prompt's PLE rows upfront.

## 100-Step Smoke Test

- Verify PLE table lookup indices match exact `token_ids` across CPU-to-device async prefetching (zero stale buffer / race condition check by running with `non_blocking=False` reference and asserting bitwise equality).
- Confirm that swapping `ple_tables` to zero alters layer outputs as expected and that gradient updates on `ple_tables[l]` are strictly sparse to tokens appearing in the batch.
- Log DMA transfer time vs layer forward+backward compute time to ensure prefetching stays hidden beneath compute.

## Tradeoffs, Failure Modes & Scale Behavior

- **Large-batch throughput:** During high-batch pre-training, gathering `V`-row tables across PCIe/NVMe can stall if batch tokens touch nearly the entire vocabulary every step—keep tables on HBM/SparseCores (TPU) during pre-training and offload only at low-batch edge/inference time.
- **Storage footprint vs RAM footprint:** PLE cuts **active accelerator RAM** drastically (`E2B`/`E4B` runtime footprint for raw `5B`/`8B` weights) without shrinking total on-disk checkpoint size.
- **Vocabulary coupling:** Resizing or changing the tokenizer breaks all `L` per-layer tables simultaneously, requiring careful embedding transfer if switching tokenizers.
