---
id: stateful-dataloader-resumption-bugs
name: "Stateful Dataloader Resumption & Silent DP-Size Permutation Bugs"
hardware_backends: [hardware-agnostic, cuda-multi-node]
category: fault-tolerance-ops
modalities:
  - modality-agnostic
era: 2023
summary: "Prevents silent data skipping, duplicated token replay, and permutation desync across mid-run restarts—especially when resuming with a changed DP world size or batch size—by persisting exact shard/sample/token cursors plus RNG states via stateful streaming dataloaders (mosaicml/streaming), asserting topology invariants, and logging hashed batch fingerprints across restart boundaries."
optimizes:
  - stability
  - sample-efficiency
evidence_tier: T4_practitioner_lore
aliases:
  - Stateful Dataloader
  - StreamingDataset Resumption
  - DP-Size Resumption Bug
  - Deterministic Restart Audit
  - Batch Fingerprint Verification
scale_regimes:
  - small-mid
  - large
  - frontier
scaling_verdict: scales-up
trades_off: []
blast_radius: data-pipeline
symptoms_addressed:
  - loss-spike
  - slow-convergence
  - val-downstream-mismatch
edges:
  requires: []
  synergizes_with:
    - async-checkpointing-and-elastic-recovery
    - in-memory-p2p-and-unified-checkpointing
    - batch-invariant-deterministic-kernels
    - data-constrained-epoch-scaling
  conflicts_with: []
  evolved_from: []
observations:
  - source_label: "MosaicML StreamingDataset (mosaicml/streaming)"
    date: "2023-05"
    scale:
      params_total: "Production LLM pre-training runs across elastic DP clusters"
      precision: "bf16/fp8"
    outcome: positive
    metric: "deterministic_mid_epoch_resumption"
    delta: "Persisted exact canonical sample/shard/epoch state independently of DP rank counts so mid-epoch restarts resume at the exact next sample without replaying already-seen data or crashing"
    notes: "Uses deterministic canonical shard shuffling algorithms designed to survive restarts across varying world sizes."
    source_url: "https://github.com/mosaicml/streaming"
    locator: "README & streaming/base/dataset.py (state_dict)"
  - source_label: "OLMo-core Issue #929 (allenai/OLMo-core)"
    date: "2025-04"
    scale:
      params_total: "OLMo-core distributed pre-training pipeline"
      precision: "bf16"
    outcome: negative
    metric: "silent_resumption_divergence"
    delta: "Documented silent dataloader resumption bugs when restoring checkpoints under changed global batch/DP configurations, causing mismatched token streams and duplicated/skipped samples without raising runtime exceptions"
    notes: "Exemplifies a pervasive class of silent restart bugs across custom distributed LLM samplers."
    source_url: "https://github.com/allenai/OLMo-core/issues/929"
    locator: "Issue #929 description & reproducer"
  - source_label: "Hugging Face Ultra-Scale Playbook (2025)"
    date: "2025-02"
    scale:
      params_total: "Multi-node LLM pre-training stacks"
      precision: "bf16/fp8"
    outcome: positive
    metric: "engineering_best_practice"
    delta: "Explicitly highlights saving exact dataloader cursors + RNG states alongside model/optimizer checkpoints to prevent repeated-data overfitting across frequent frontier restarts"
    notes: "Particularly acute on 10K+ GPU runs experiencing dozens to hundreds of unexpected restarts."
    source_url: "https://huggingface.co/spaces/nanotron/ultrascale-playbook"
    locator: "Data Loading & Checkpointing sections"
assumptions:
  relies_on:
    - "Global deterministic sample ordering defined independently of local num_workers or transient DP rank counts"
    - "Explicit checkpointing of dataloader state_dict (epoch, sample_in_epoch, shard offsets, prefetch cursor, worker RNG)"
    - "Zero silent dropping or re-bucketing of tail tokens across restart boundaries"
  why_it_stalled: "Standard PyTorch DataLoader lacks mid-epoch cursor serialization, while custom ring/bucketed samplers couple token indices tightly to (dp_world_size, micro_batch_size, num_workers), causing silent corruption whenever a run resumes on a resized or elastic cluster."
sources:
  - title: "MosaicML Streaming (Deterministic Resumable Datasets)"
    url: "https://github.com/mosaicml/streaming"
    kind: repository
  - title: "OLMo-core Issue #929 (Dataloader Resumption Bug)"
    url: "https://github.com/allenai/OLMo-core/issues/929"
    kind: issue
  - title: "Hugging Face Ultra-Scale Playbook"
    url: "https://huggingface.co/spaces/nanotron/ultrascale-playbook"
    kind: docs
---

## Problem & Motivation

Every multi-node pre-training run crashes dozens to hundreds of times. A naive PyTorch `DataLoader` restarts at **sample 0** on every crash—meaning a 100-crash run quietly **trains on the first 5% of its corpus 20× over** while leaving the tail of the dataset completely unseen!

Even worse are **silent resumption bugs in "resumable" custom samplers**:
- Resuming after a node loss with a **changed `DP` world size** (`512 -> 496`) or **changed `global_batch_size` / `num_workers`** shifts modulo shard slicing (`idx % dp_size`) and permutation bucket offsets.
- **Prefetch buffers** (`prefetch_factor * num_workers` batches queued ahead in worker processes) advance the dataset iterator *past* the checkpointed `step`, silently skipping thousands of unseen sequences on every restart!
- None of these throw an exception. Training keeps logging plausible loss curves while silently **memorizing duplicate prefixes** or dropping entire domain shards (`data-constrained-epoch-scaling`).

## Mechanism & Clean-Room Architecture

A bulletproof resumable pre-training dataloader obeys **three strict invariants**:

1. **Canonical Global Stream (Topology-Independent):** Define the shuffled epoch order over a **canonical global sample index `0..N-1`** (keyed strictly by `(epoch, seed)`—never by `dp_rank` or `num_workers`). Persist a single exact scalar cursor **`samples_seen`** (or exact `(epoch, sample_offset, token_offset)` per domain stream in multi-source mixing!).
2. **Exact Step-Aligned State Capture (No Prefetch Drift):** Stamp the exact `cursor_after_batch` metadata *inside each yielded batch dictionary*, and save **the cursor belonging to the last *committed optimizer step***—never the live iterator's ahead-of-time cursor!
3. **Cryptographic Restart Fingerprints:** On every step (or every `K` steps), hash the global batch's token IDs (`blake2b` / `sha256` prefix) and write it into the checkpoint manifest. After resuming at step `S`, compare the first batch hash against step `S` / `S+1` from an uninterrupted run!

```python
import hashlib
import torch

def batch_fingerprint(input_ids: torch.Tensor) -> str:
    """Fast deterministic hash of a batch's token IDs to verify zero silent drift across restarts."""
    # Move compact contiguous view (or sample first/last rows on huge batches) to CPU bytes
    raw = input_ids.detach().to(torch.int32).cpu().numpy().tobytes()
    return hashlib.blake2b(raw, digest_size=8).hexdigest()

class TopologySafeCursor:
    """Minimal canonical state dict independent of dp_world_size / num_workers."""
    def __init__(self, dataset_seed: int, seq_len: int):
        self.dataset_seed = dataset_seed
        self.seq_len = seq_len
        self.epoch = 0
        self.global_sample_offset = 0  # exact canonical sample index already committed

    def state_dict(self) -> dict:
        return {
            "version": 1,
            "dataset_seed": self.dataset_seed,
            "seq_len": self.seq_len,
            "epoch": self.epoch,
            "global_sample_offset": self.global_sample_offset,
        }

    def load_state_dict(self, state: dict):
        assert state["dataset_seed"] == self.dataset_seed, "Dataset seed changed on resume!"
        assert state["seq_len"] == self.seq_len, "seq_len mismatch; requires explicit token-offset translation!"
        self.epoch = state["epoch"]
        self.global_sample_offset = state["global_sample_offset"]

    def slice_for_step(self, global_batch_samples: int, dp_rank: int, dp_size: int):
        """Assign global sample indices cleanly across ANY new dp_size."""
        start = self.global_sample_offset
        indices = list(range(start, start + global_batch_samples))
        local = indices[dp_rank::dp_size]  # even after dp_size change, ZERO overlap with prior steps!
        return local
```

## Practitioner Gotchas & Code-vs-Paper Divergences

- **Prefetch Off-By-`K` Skipping:** If your checkpoint saves `dataloader.state_dict()` *after* calling `next(loader)` with `prefetch_factor=4, num_workers=8`, the saved offset is silently ahead by up to `32` batches! Always attach the cursor to each batch and save `batch["cursor_after"]` on the exact committed step.
- **Un-persisted `DataMixer` / Curriculum State:** Dynamic data mixing weights (`online-dynamic-data-mixing`), multi-domain round-robin ratios, and sequence-length packing tail buffers often live in separate Python objects outside `dataloader.state_dict()`. Forgetting to serialize them silently resets the curriculum to step 0 (e.g., triggering a massive loss spike if you just entered a high-quality annealing phase!).
- **`itertools.islice` Fast-Forward Stalls:** Naive loaders that "resume" at step `200,000` by reading and discarding 200,000 batches from step 0 take **hours** to restart! Use O(1) seekable shard offsets (like `mosaicml/streaming` or memory-mapped token `.bin` arrays).
- **Drop-Last & Tail Rounding on `DP` Change:** Changing `DP` from `64` to `62` changes `global_batch_samples % dp_size`—either triggering a collective hang or dropping tokens unless the batch size / grad-accum schedule is adjusted explicitly.
- **Sudden Loss Dip After Crash = Duplicate Replay!** Ironically, the classic diagnostic signature of a broken dataloader restart is a **suspicious *drop* in training loss** right after resume (because the model is suddenly seeing memorized earlier batches again!) followed by worse validation loss.

## Knobs & Hyperparameters

| Knob | Typical Range | Effect & Tuning Rule |
|---|---|---|
| `log_batch_fingerprint` | Every `1` or `10` steps | Tiny CPU cost (<0.1 ms); catches silent data drift immediately on resume. |
| `persist_domain_cursors` | `True` (all streams) | Track exact per-domain offsets independently when using weighted data mixing. |
| `assert_seed_on_resume` | `True` (strict) | Never silently override `dataset_seed` or shuffle salt on restart. |
| `fast_seek_shards` | `True` (`O(1)` seek) | Avoid sequential fast-forward loops when resuming past 100K+ steps. |
| `warn_on_dp_change` | `True` (strict test) | Force explicit topology-resumption validation whenever `dp_size` or `num_workers` changes. |

## 100-Step Smoke Test

1. Run steps `0–60` uninterrupted (`num_workers=4`, `dp_size=2`), logging **`batch_fingerprint(input_ids)`**, `loss`, and `grad_norm` at every step; save a checkpoint at step `30`.
2. Kill and resume from step `30` twice:
   - **Test A (Same Topology):** `dp_size=2, num_workers=4` — assert **exact identical `batch_fingerprint`** for steps `31–60`!
   - **Test B (Changed Topology):** `dp_size=1` (or `4`) with `num_workers=2` — assert the **set** of global sample IDs seen across steps `31–60` matches Test A with **zero duplicates and zero skipped samples**!
3. Confirm resume seek time from step 30 (and mocked offset `100,000`) completes in `< 5 seconds`.

## When NOT to Use

- No exceptions! Every pre-training run lasting longer than a single unbroken test should enforce canonical stateful cursor resumption and restart batch fingerprinting—even on 1 GPU.
