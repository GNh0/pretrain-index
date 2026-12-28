---
id: alphafold-3-stack
name: "AlphaFold 3 (2024) Pairformer + All-Atom Diffusion Stack"
year: 2024
scale_regime: small-mid
modalities:
  - bio-scientific
params_total: "~370M (48-block Pairformer trunk + all-atom diffusion module)"
params_active: "~370M"
tokens: "Experimental PDB complexes + massive distilled structure dataset"
summary: "Replaces AlphaFold 2's MSA-heavy Evoformer and rigid-frame IPA Structure Module with a lighter 4-block MSA embedder, a 48-block Pairformer trunk, and a generative all-atom coordinate diffusion module modeling proteins, DNA/RNA, ligands, and ions jointly."
techniques:
  - all-atom-pairformer-biomolecular-pretraining
  - ddpm-and-score-based-diffusion
  - adamw-decoupled
sources:
  - title: "Accurate structure prediction of biomolecular interactions with AlphaFold 3"
    url: "https://doi.org/10.1038/s41586-024-07487-w"
    kind: paper
---

## Stack Overview

AlphaFold 3 generalized structural biology prediction from single-chain/multimer proteins to unified **all-atom biomolecular complexes** (proteins, DNA, RNA, small-molecule ligands, covalent modifications, and ions) by discarding hand-engineered protein torsion frames in favor of a generative 3D coordinate diffusion head.

- **Unified Tokenization:** Represents proteins and nucleic acids at single-residue/nucleotide token granularity while expanding small-molecule ligands and modified residues into per-atom tokens — yielding single representation `(n, 384)` and pairwise representation `(n, n, 128)` tensors fed into the trunk.
- **MSA Compression + 48-Block Pairformer Trunk:** Drastically downsizes evolutionary alignment processing to a lightweight **4-block MSA module** that injects co-evolutionary signal into the pair representation, handing off the heavy geometric reasoning to a **48-block Pairformer** (`all-atom-pairformer-biomolecular-pretraining`) combining triangular multiplicative updates, triangular self-attention, and SwiGLU transitions over pair and single representations (with zero MSA track inside the trunk).
- **Generative All-Atom Diffusion Module:** Replaces AF2's Invariant Point Attention (IPA), residue rigid-body frames, and FAPE loss with an EDM-style **`ddpm-and-score-based-diffusion`** module operating directly on raw 3D Cartesian atomic coordinates (with random SE(3) rotation/translation data augmentation replacing explicit hard SE(3) equivariance layers—contrasting with hard-equivariant force-field architectures documented alongside it in `equivariant-3d-molecular-pretraining`, e.g., MACE; omitted from `techniques:` to avoid misleading equivariant-architecture searches). Conditioned on trunk single/pair embeddings, it iteratively denoises noisy atom clouds into physically coherent complexes using weighted MSE coordinate loss + smooth LDDT/bond-length penalties.
- **Data & Training:** Trained on virtually all experimental structures in the Protein Data Bank (PDB) across multi-chain complexes plus extensive cross-distilled synthetic structures (protein, RNA, and complex predictions) using `adamw-decoupled` and multi-stage crop-size scaling (`384 -> 640 -> 768` tokens).

## Key Differentiators vs Prior Era

- Eliminated protein-specific inductive biases (amino-acid backbone frames, torsion angles, explicit equivariant IPA) so a single model seamlessly predicts arbitrary chemical modalities — antibodies, RNA, DNA, covalent PTMs, and drug-like ligands.
- Slashed MSA compute footprint by moving co-evolutionary compression out of the 48-block trunk into a 4-block side module, enabling deeper pairwise reasoning per FLOP.
- Switched from deterministic regression (AF2) to generative **coordinate diffusion**, producing calibrated multi-sample ensembles alongside a confidence head (pLDDT, PAE, ipTM) that detects hallucinated disordered regions.

## Known Unablated / Confounded Choices

- Because diffusion generates plausible local stereochemistry even in unstructured regions, AlphaFold 3 required explicit **cross-distillation** from AF2-style models and disorder filters to prevent hallucinating spurious helices in intrinsically disordered regions (IDRs).
- Training relies heavily on PDB structural bias and proprietary multi-stage distillation sets; chirality/steric clash rates and zero-shot docking generalization on truly novel chemical scaffolds remain partially limited by training distribution coverage.
