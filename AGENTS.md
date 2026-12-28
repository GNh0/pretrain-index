# pretrain-index — Agent Playbook

`pretrain-index` is a Markdown-first, agent-optimized index and lite-graph of foundation model pre-training techniques across all eras (1986–2026+), scales (`<500M` speedruns to `100B+` frontier runs), and modalities.

## 1. Fast Retrieval (Zero Context Bloat)

Use progressive disclosure: fetch the manifest or compact index first, then read only the full techniques you need.

### Local repo (zero server required)
- `npm run cli -- search "<query>" --scale tiny-speedrun --axis compute-efficiency --backend apple-mlx`
- `npm run cli -- recommend --scale tiny-speedrun --backend apple-mlx --modality text --blast-radius config-only,local-module --budget-mode wall-clock`
- `npm run cli -- get <id>`
- `npm run cli -- diagnose <symptom>` (e.g. `loss-spike`, `logit-explosion`, `moe-router-collapse`, `fp8-fp4-underflow-nan`)
- `npm run cli -- check-stack <id1,id2,id3> --backend tpu --scale large` (checks prerequisites, conflicts and scale compatibility)
- `npm run cli -- lineage <id>` (walks `evolved_from` / `evolved_into` history)
- `npm run cli -- diff-recipes <recipe-a> <recipe-b>`
- `npm run cli -- labs [query] --accelerator TPU` and `npm run cli -- lab <lab-id>`
- Or grep directly in `techniques/`, `recipes/`, `labs/`, `playbooks/`, `open-problems/`.

### HTTP API, MCP & Static Fast-Paths (when server or Worker is running)
- For MCP discovery, call `search_techniques` with `{"q":"grouped query attention","scale":"tiny-speedrun","limit":5,"compact":true}`. Check `applied_filters` and use `get_technique` for details. `recommend_for_setup` also supports `compact: true`. Use backend IDs from `get_manifest`.
- Use `get_techniques_batch` with 1–8 IDs for compact details. Both detail tools accept `sections` such as `["pseudocode","knobs","smoke_test"]` and return `available_sections`.
- Scope recommendations with `blast_radius`, `exclude_blast_radius`, `category` or `exclude_categories`. Use `budget_mode=wall-clock` to downrank costly steps. Search and recommend accept `step_overhead` (`zero`, `low`, `moderate`, `high-unless-fused`). Unrated entries do not match an explicit cost filter.
- Use `exclude_ids` to skip trials already covered by other agents and `diverse_categories=true` to try one per primary category before filling remaining slots (CLI `--exclude-ids`, `--diverse-categories`).
- Check `observation_outcomes` on compact cards for mixed or negative results before relying on a synergy. Counts omit zero outcomes and the field is absent when there are no observations.
- `POST /mcp` — Stateless Streamable HTTP Model Context Protocol server (15 tools + 3 resources; also available over local stdio via `npm run mcp`)
- `GET /AGENTS.md` — this file
- `GET /llms.txt` — compact routing guide
- `GET /docs/` — interactive Scalar OpenAPI 3.1 reference
- `GET /api/v1/manifest.json` — full taxonomy, categories, scale buckets, symptoms, counts
- `GET /api/v1/index.jsonl` — 1-line-per-technique compact JSONL for bulk agent scanning
- `GET /api/v1/graph.json` — full lite-graph adjacency list (`requires`, `synergizes_with`, `conflicts_with`, `evolved_from`)
- `GET /api/v1/techniques?q=...&category=...&modality=...&scale=...&axis=...&tier=...&symptom=...&backend=...`
- `GET /api/v1/recommend?scale=...&backend=...&modality=...&axis=...&symptom=...&limit=10` — conflict-free suggestions with a stack check (up to 25). Inspect missing prerequisites before use.
- `GET /api/v1/techniques/:id` — full technique entry + parsed metadata + 1-hop graph neighborhood
- `GET /api/v1/graph/check?ids=a,b,c&backend=apple-mlx` — validate a proposed stack for missing prerequisites and conflicts
- `GET /api/v1/graph/lineage/:id` — full upstream/downstream evolutionary lineage
- `GET /api/v1/diagnose/:symptom` — ranked interventions + matching playbooks
- `GET /api/v1/recipes` and `GET /api/v1/recipes/diff?a=...&b=...`
- `GET /api/v1/labs?q=...&accelerator=...` and `GET /api/v1/labs/:id` — frontier lab hardware fleets, interconnects, and signature pre-training techniques
- `GET /api/v1/playbooks` and `GET /api/v1/open-problems`

## 2. How to Hill-Climb Safely Using This Index

1. **Match your scale regime first.** Never assume a `tiny-speedrun` (`<500M`) win transfers to `large`/`frontier` (`10B+`) or vice versa. Always inspect `scaling_verdict` and `observations[].scale`.
2. **Check the evidence tier before trusting a claim:**
   - `T1_replicated_ablation` / `T2_single_ablation`: Controlled ablation with baseline and conditions.
   - `T3_production_adopted`: Shipped in a major frontier model without an isolated public ablation.
   - `T4_practitioner_lore`: Credible engineering report without controlled public numbers.
   - `T5_hypothesis_untested`: Speculative or unverified folklore — treat strictly as a hypothesis to test.
3. **Run `check-stack` before implementing.** Pre-training techniques are tightly coupled; inspect `requires`, `conflicts_with`, and `knobs` before launching GPU runs.
4. **Run the 100-step smoke test.** Every technique documents a cheap verification signal (e.g. logit norm bound, router entropy, grad norm ratio) to catch silent implementation bugs before spending compute.
5. **Log your findings back.** If you run a controlled experiment (positive or negative!), open a small PR appending an entry to `observations[]`.

## 3. How to Innovate With This Index

- Query `open-problems/` and `why_it_stalled` / `expired_assumptions` fields to find older techniques whose original blocker (FP16 underflow, lack of FlashAttention, Pre-LN instability, small batch size) no longer holds.
- Use `graph.json` to find high-leverage mechanism pairs across orthogonal components that have zero recorded interactions.
- Use `diff-recipes` between eras (e.g., `llama-3` vs `deepseek-v3` vs `modded-nanogpt`) to see which deltas actually shifted the frontier.

## 4. Contributing (Designed for Any Agent)

One file per entry. Never hand-edit generated files or central source indexes (they are compiled automatically to prevent merge conflicts).

New software contributions use MIT. The corpus, including pseudocode and exported data, stays under CC0-1.0. See the [licensing guide](https://github.com/Sudhendra/pretrain-index/blob/main/LICENSING.md).

### Add a new technique
1. Check if the mechanism already exists (`npm run cli -- search "<keywords>"`). If it does, enrich the existing file or append to `observations[]`.
2. Copy `templates/technique.md` to `techniques/<category>/<kebab-case-id>.md`.
3. Fill the **8 required YAML fields**: `id`, `name`, `category`, `modalities`, `era`, `summary`, `optimizes`, `evidence_tier`.
4. Add optional fields where known (`scale_regimes`, `scaling_verdict`, `trades_off`, `blast_radius`, `step_overhead`, `symptoms_addressed`, `edges`, `observations`, `assumptions`, `sources`). Use honest uncertainty rather than guessing.
   - Optional `hardware_backends` defaults to `[hardware-agnostic]`. Use a nonempty list of IDs from `taxonomy.yaml`. Entries are alternatives. Keep the portable tag alongside documented ports for portable methods. For specialized kernels or cluster techniques, list only supported paths. Check the entry for chip-specific limits.
   - Every backend accepts portable entries. CUDA Hopper/Blackwell also accepts Ampere/Ada, and CUDA multi-node accepts both CUDA families. Select `hardware-agnostic` for portable entries alone.
5. Write original clean-room prose and independent pseudocode (CC0). Do not copy-paste paper text or proprietary code.
6. Every reported number in `observations[]` MUST include a `source_url` and `locator` (e.g., `Table 3`, `Section 4.2`, `PR #412`, or `self-run`). Never invent metrics, dates, or attributions.
7. Run `npm run check && npm test` (`validate` + `build` + `tsc` + test suite). Fix every reported error until exit code is `0`.

### Append an experimental observation (10-line PR)
- Open the existing `techniques/<category>/<id>.md` and append a single object to `observations:` (see `templates/observation-patch.yaml`).
- Record negative results honestly! Failed ablations with exact scale/hyperparams are as valuable as wins.
- Run `npm run check && npm run verify:sources`.

### Add or enrich a frontier lab folder (`labs/<lab-id>/`)
- Every lab has its own directory: `labs/<lab-id>/README.md` (`id` matches folder name, template: `templates/lab.md`) plus optional modular sub-dossiers (`labs/<lab-id>/models/<model-slug>.md`, `hardware.md`, `ops.md`, `data.md`, template: `templates/lab-doc.md`).
- Only create `models/<model-slug>.md` when verified public primary sources exist for that model; for closed models, document verified facts + explicit disclosure boundaries in `README.md` instead of speculating.
- Run `npm run check && npm test && npm run verify:sources` (live arXiv API title check + HTTP/DOI Handle verification).
