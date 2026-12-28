# Contributing to pretrain-index

`pretrain-index` is designed so both humans and autonomous agents can contribute in parallel with **zero merge conflicts**, **compiler-style schema validation**, **executable Python checks**, and **live citation verification**.

## Licensing your contribution

By submitting a PR, you agree to contribute your original software changes under [MIT](LICENSE) and to dedicate your original knowledge base contributions, including example snippets, under [CC0 1.0](LICENSES/CC0-1.0.txt). If you update a technique and the CLI in the same PR, each part follows its own terms. Only contribute work you have the right to share on those terms.

If you opened a PR before [#11](https://github.com/Sudhendra/pretrain-index/pull/11) merged, your original submission keeps its existing terms. We'll ask for explicit permission before treating that code as MIT. See [LICENSING.md](LICENSING.md) for the cutoff and earlier grants.

## Core Rules

1. **One file per entry.** Add or edit only the relevant Markdown file in `techniques/`, `recipes/`, `labs/<lab-id>/`, `playbooks/`, or `open-problems/`. Never hand-edit `.generated/` or `SOURCES.md` (they are compiled automatically).
2. **Only 8 required YAML fields** for a technique (`id`, `name`, `category`, `modalities`, `era`, `summary`, `optimizes`, `evidence_tier`). Rich fields (`status`, `scale_regimes`, `edges`, `observations`, `symptoms_addressed`, `assumptions`, `sources`) are optional and can be enriched incrementally in follow-up PRs.
3. **Provenance over completeness.** Never guess numbers, dates, or citations. Every entry in `observations[]` must cite a `source_url` and a `locator` (e.g., `Table 2`, `Section 3.1`, `PR #84`, or `local-repro`). If a claim is tribal knowledge without controlled numbers, mark `evidence_tier: T4_practitioner_lore` or `T5_hypothesis_untested`.
4. **Record negative results.** Failed ablations, architectural reversals (e.g., MiniMax-M2 reverting from linear attention back to full GQA), scale inversions (`<500M` wins that vanish at `7B+`), and regressions are first-class citizens — use the [Negative Result issue template](.github/ISSUE_TEMPLATE/negative-result.md) or append directly to `observations[]` with `outcome: negative` or `mixed`.
5. **Clean-room prose (CC0 1.0).** Write original explanations and independent minimal pseudocode. Do not paste copyrighted paper text, figures, or non-permissive code.
6. **Public sources only & honest disclosure boundaries.** Never include confidential, NDA-protected, leaked, or unverified rumor specs. For closed-frontier labs, document what is publicly verified (`T1`–`T3`) and explicitly list what remains undisclosed.

## Inclusion Bar (Fighting Taxonomy Bloat)

To keep signal density high over years of frontier research, follow this split:

- **Open a NEW technique file (`techniques/<category>/<id>.md`)** only when introducing a genuinely distinct, reusable pre-training mechanism, objective, optimizer, kernel, data pipeline, or systems pattern backed by verifiable primary evidence (or credible practitioner lore `T4` used in real runs).
- **Open a 10-line Observation Patch (default path!)** when adding follow-up ablations, new scale-regime replications, **negative / failed scale transfers**, or new frontier-model adoptions of an *existing* mechanism. Always search first (`npm run cli -- search "<keywords>"`) and append to `observations[]` rather than creating overlapping files.
- **Epistemic tier discipline (`T1` vs. `T2` vs. `T3`):**
  - Use `T1_replicated_ablation` only when a mechanism has controlled ablations replicated across independent labs, model families, or distinct primary observations.
  - Keep single-paper controlled ablations at `T2_single_ablation`.
  - Keep unablated frontier shipping disclosures at `T3_production_adopted`.
- **Lifecycle & freshness metadata:**
  - Never delete historical techniques when superseded — preserve lineage and optionally set `status: active | superseded | historical | contested` on techniques.
  - Set `last_verified: YYYY-MM-DD` on `labs/` dossiers when refreshing hardware or model disclosures.
  - For fragile non-arXiv blogs or vendor docs, optionally include `archive_url: https://web.archive.org/web/...` alongside `url` in `sources[]` to defend against link rot.

## Contributing to Frontier Labs (`labs/<lab-id>/`)

Each frontier lab lives in its own directory under `labs/<lab-id>/` so contributors can track hardware fleets, cluster ops, and individual model runs cleanly without colliding on a single giant file:

```text
labs/
└── <lab-id>/
    ├── README.md              # Required: org overview, hardware_fleet[], signature_techniques[], disclosure boundaries
    ├── hardware.md            # Optional: deep cluster / interconnect / storage dossier (kind: hardware)
    ├── ops.md                 # Optional: reliability, SDC, fault-tolerance & checkpointing notes (kind: ops)
    └── models/
        └── <model-slug>.md    # Optional: per-model pre-training deep dive (kind: model)
```

### Add a new frontier lab folder
```sh
mkdir -p labs/<lab-id>
cp templates/lab.md labs/<lab-id>/README.md
# Set id: <lab-id> to match the directory name, add hardware_fleet[], signature_techniques[], last_verified, and primary sources[]
npm run check && npm test && npm run verify:sources -- --strict-titles --files labs/<lab-id>/README.md
```

### Add a model, hardware, or ops sub-dossier to an existing lab
```sh
mkdir -p labs/<lab-id>/models
cp templates/lab-doc.md labs/<lab-id>/models/<model-slug>.md
# Set id: <model-slug>, lab: <lab-id>, kind: model | hardware | ops | data | note
npm run check && npm test && npm run verify:sources -- --strict-titles --files labs/<lab-id>/models/<model-slug>.md
```

- **When to add a `models/<model-slug>.md` sub-dossier:** Only when there are verified public technical disclosures (arXiv report, model card / HF `config.json`, official engineering post, or open-source repo) for that specific model run. Do **not** create speculative model files for closed models whose architecture/training hyperparameters are undisclosed.
- Every sub-dossier is automatically validated by `src/parser.ts`, compiled into `GET /api/v1/labs/:id` (`documents[]`), exposed to MCP (`get_lab`), rendered in the Web UI's **Labs & Hardware** tab, and included in `SOURCES.md` and `npm run verify:sources`.

## Automated CI Gates & Local Verification

Every pull request automatically runs:
1. `npm run check` — Zod schema validation, GitHub MathJax / table hygiene lint, SQLite + static build, and TypeScript strict check.
2. `npm test` — SQLite ↔ MemoryCatalogStore parity, HTTP/MCP endpoint tests, and permanent lite-graph invariants (`0` isolated nodes, `0` reverse-chronology `evolved_from`/`requires`, `0` asymmetric `conflicts_with`, `0` transitive `requires`↔`conflicts_with` contradictions, `0` alias collisions).
3. `npm run lint:python` — Python `ast.parse` syntax check + silent PyTorch fancy-index in-place footgun scan across every `python` snippet in `techniques/`.
4. **Diff-scoped live citation verification** (`npm run verify:sources -- --strict-titles --files ...`) — verifies every arXiv ID & title and every DOI/HTTP URL in files changed by the PR.

```sh
# 1. Copy the relevant template
cp templates/technique.md techniques/<category>/<kebab-id>.md
# or: cp templates/lab-doc.md labs/<lab-id>/models/<model-slug>.md

# 2. Validate schema, lite-graph integrity, SQLite/Worker parity, Python snippets & tests
npm run check && npm test && npm run lint:python

# 3. Regenerate SOURCES.md (when adding new URLs) and run live arXiv + HTTP/DOI checks on your changed files
npm run generate:sources
npm run verify:sources -- --strict-titles --files "techniques/<category>/<kebab-id>.md"
```

See [AGENTS.md](AGENTS.md) for full agent instructions, [CITATION.cff](CITATION.cff) for citing archival snapshots, and [taxonomy.yaml](taxonomy.yaml) for all valid enums.
