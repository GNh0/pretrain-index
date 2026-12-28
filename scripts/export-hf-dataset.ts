import { copyFileSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { validateCorpus } from "../src/parser.ts";
import { ROOT_DIR } from "../src/schema.ts";

function canonicalizeUrl(raw: string): string {
  try {
    const u = new URL(raw);
    u.hash = "";
    const arxivMatch = u.pathname.match(/^\/(?:abs|pdf)\/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?$/);
    if (u.hostname.endsWith("arxiv.org") && arxivMatch) {
      return `https://arxiv.org/abs/${arxivMatch[1]}`;
    }
    return u.toString().replace(/\/$/, "");
  } catch {
    return raw.trim();
  }
}

function writeJsonl(path: string, rows: unknown[]) {
  const content = rows.map((r) => JSON.stringify(r)).join("\n") + (rows.length ? "\n" : "");
  writeFileSync(path, content, "utf8");
}

function main() {
  const outArgIdx = process.argv.indexOf("--out");
  const outDir = resolve(ROOT_DIR, outArgIdx !== -1 && process.argv[outArgIdx + 1] ? process.argv[outArgIdx + 1] : ".generated/hf-dataset");

  const { corpus, errors } = validateCorpus(ROOT_DIR);
  if (errors.length > 0) {
    console.error(`Cannot export HF dataset: ${errors.length} validation error(s).`);
    process.exit(1);
  }

  rmSync(outDir, { recursive: true, force: true });
  mkdirSync(resolve(outDir, "data"), { recursive: true });

  // 1. techniques.jsonl
  const techniqueRows = corpus.techniques.map((t) => ({
    id: t.meta.id,
    name: t.meta.name,
    category: t.meta.category,
    modalities: t.meta.modalities,
    era: t.meta.era,
    status: t.meta.status ?? "active",
    summary: t.meta.summary,
    optimizes: t.meta.optimizes,
    trades_off: t.meta.trades_off,
    evidence_tier: t.meta.evidence_tier,
    hardware_backends: t.meta.hardware_backends,
    scale_regimes: t.meta.scale_regimes,
    scaling_verdict: t.meta.scaling_verdict,
    blast_radius: t.meta.blast_radius ?? null,
    symptoms_addressed: t.meta.symptoms_addressed,
    aliases: t.meta.aliases,
    requires: t.meta.edges.requires,
    synergizes_with: t.meta.edges.synergizes_with,
    conflicts_with: t.meta.edges.conflicts_with,
    evolved_from: t.meta.edges.evolved_from,
    observations_count: t.meta.observations.length,
    sources_count: t.meta.sources.length,
    rel_path: t.relPath,
    markdown: t.body,
  }));

  // 2. observations.jsonl
  const observationRows: unknown[] = [];
  for (const t of corpus.techniques) {
    for (const o of t.meta.observations) {
      observationRows.push({
        technique_id: t.meta.id,
        technique_name: t.meta.name,
        category: t.meta.category,
        source_label: o.source_label,
        date: o.date ?? null,
        outcome: o.outcome,
        metric: o.metric,
        delta: o.delta,
        params_total: o.scale?.params_total ?? null,
        params_active: o.scale?.params_active ?? null,
        tokens: o.scale?.tokens ?? null,
        seq_len: o.scale?.seq_len != null ? String(o.scale.seq_len) : null,
        batch_tokens: o.scale?.batch_tokens ?? null,
        precision: o.scale?.precision ?? null,
        hardware: o.scale?.hardware ?? null,
        notes: o.notes ?? null,
        source_url: o.source_url,
        locator: o.locator,
      });
    }
  }

  // 3. edges.jsonl
  const edgeRows: Array<{ src: string; rel: string; dst: string }> = [];
  for (const t of corpus.techniques) {
    for (const dst of t.meta.edges.requires) edgeRows.push({ src: t.meta.id, rel: "requires", dst });
    for (const dst of t.meta.edges.synergizes_with) edgeRows.push({ src: t.meta.id, rel: "synergizes_with", dst });
    for (const dst of t.meta.edges.conflicts_with) edgeRows.push({ src: t.meta.id, rel: "conflicts_with", dst });
    for (const dst of t.meta.edges.evolved_from) edgeRows.push({ src: t.meta.id, rel: "evolved_from", dst });
  }

  // 4. recipes.jsonl
  const recipeRows = corpus.recipes.map((r) => ({
    id: r.meta.id,
    name: r.meta.name,
    year: r.meta.year,
    scale_regime: r.meta.scale_regime,
    modalities: r.meta.modalities,
    params_total: r.meta.params_total,
    params_active: r.meta.params_active ?? null,
    tokens: r.meta.tokens,
    summary: r.meta.summary,
    techniques: r.meta.techniques,
    rel_path: r.relPath,
    markdown: r.body,
  }));

  // 5. labs.jsonl & lab_docs.jsonl
  const labRows = corpus.labs.map((l) => ({
    id: l.meta.id,
    name: l.meta.name,
    region: l.meta.region,
    openness: l.meta.openness,
    last_verified: l.meta.last_verified ?? null,
    primary_accelerators: l.meta.primary_accelerators,
    interconnects: l.meta.interconnects,
    flagship_models: l.meta.flagship_models,
    summary: l.meta.summary,
    signature_techniques: l.meta.signature_techniques,
    recipes: l.meta.recipes,
    hardware_fleet_json: JSON.stringify(l.meta.hardware_fleet),
    rel_path: l.relPath,
    markdown: l.body,
  }));

  const labDocRows = corpus.labDocs.map((d) => ({
    id: d.meta.id,
    lab: d.meta.lab,
    kind: d.meta.kind,
    title: d.meta.title,
    year: d.meta.year ?? null,
    last_verified: d.meta.last_verified ?? null,
    summary: d.meta.summary,
    techniques: d.meta.techniques,
    rel_path: d.relPath,
    markdown: d.body,
  }));

  // 6. playbooks.jsonl & open_problems.jsonl
  const playbookRows = corpus.playbooks.map((p) => ({
    id: p.meta.id,
    name: p.meta.name,
    target_scale_regimes: p.meta.target_scale_regimes,
    symptoms: p.meta.symptoms,
    summary: p.meta.summary,
    techniques: p.meta.techniques,
    rel_path: p.relPath,
    markdown: p.body,
  }));

  const openProblemRows = corpus.openProblems.map((o) => ({
    id: o.meta.id,
    name: o.meta.name,
    status: o.meta.status,
    modalities: o.meta.modalities,
    scale_regimes: o.meta.scale_regimes,
    related_techniques: o.meta.related_techniques,
    summary: o.meta.summary,
    rel_path: o.relPath,
    markdown: o.body,
  }));

  // 7. sources.jsonl
  const sourceMap = new Map<string, { url: string; kinds: Set<string>; titles: Set<string>; files: Set<string> }>();
  const addSource = (rawUrl: string, kind: string, title: string, relPath: string) => {
    const url = canonicalizeUrl(rawUrl);
    let rec = sourceMap.get(url);
    if (!rec) {
      rec = { url, kinds: new Set(), titles: new Set(), files: new Set() };
      sourceMap.set(url, rec);
    }
    rec.kinds.add(kind);
    if (title.trim()) rec.titles.add(title.trim());
    rec.files.add(relPath);
  };
  for (const t of corpus.techniques) {
    for (const s of t.meta.sources) addSource(s.url, s.kind, s.title, t.relPath);
    for (const o of t.meta.observations) addSource(o.source_url, "observation", o.source_label, t.relPath);
  }
  for (const r of corpus.recipes) for (const s of r.meta.sources) addSource(s.url, s.kind, s.title, r.relPath);
  for (const l of corpus.labs) for (const s of l.meta.sources) addSource(s.url, s.kind, s.title, l.relPath);
  for (const d of corpus.labDocs) for (const s of d.meta.sources) addSource(s.url, s.kind, s.title, d.relPath);

  const sourceRows = [...sourceMap.values()]
    .sort((a, b) => a.url.localeCompare(b.url))
    .map((s) => ({
      url: s.url,
      kinds: [...s.kinds].sort(),
      titles: [...s.titles].sort(),
      files: [...s.files].sort(),
      referenced_by_count: s.files.size,
    }));

  writeJsonl(resolve(outDir, "data/techniques.jsonl"), techniqueRows);
  writeJsonl(resolve(outDir, "data/observations.jsonl"), observationRows);
  writeJsonl(resolve(outDir, "data/edges.jsonl"), edgeRows);
  writeJsonl(resolve(outDir, "data/recipes.jsonl"), recipeRows);
  writeJsonl(resolve(outDir, "data/labs.jsonl"), labRows);
  writeJsonl(resolve(outDir, "data/lab_docs.jsonl"), labDocRows);
  writeJsonl(resolve(outDir, "data/playbooks.jsonl"), playbookRows);
  writeJsonl(resolve(outDir, "data/open_problems.jsonl"), openProblemRows);
  writeJsonl(resolve(outDir, "data/sources.jsonl"), sourceRows);

  // The dataset keeps the CC0 dedication even when the software license changes.
  copyFileSync(resolve(ROOT_DIR, "LICENSES/CC0-1.0.txt"), resolve(outDir, "LICENSE"));
  for (const f of ["CITATION.cff", "SOURCES.md", "AGENTS.md", "taxonomy.yaml"]) {
    copyFileSync(resolve(ROOT_DIR, f), resolve(outDir, f));
  }

  const datasetCard = `---
pretty_name: pretrain-index
license: cc0-1.0
language:
  - en
task_categories:
  - text-retrieval
  - question-answering
tags:
  - pre-training
  - foundation-models
  - llm
  - multimodal
  - knowledge-graph
  - open-science
  - mcp
configs:
  - config_name: techniques
    default: true
    data_files:
      - split: train
        path: data/techniques.jsonl
  - config_name: observations
    data_files:
      - split: train
        path: data/observations.jsonl
  - config_name: edges
    data_files:
      - split: train
        path: data/edges.jsonl
  - config_name: recipes
    data_files:
      - split: train
        path: data/recipes.jsonl
  - config_name: labs
    data_files:
      - split: train
        path: data/labs.jsonl
  - config_name: lab_docs
    data_files:
      - split: train
        path: data/lab_docs.jsonl
  - config_name: playbooks
    data_files:
      - split: train
        path: data/playbooks.jsonl
  - config_name: open_problems
    data_files:
      - split: train
        path: data/open_problems.jsonl
  - config_name: sources
    data_files:
      - split: train
        path: data/sources.jsonl
---

# pretrain-index

**GitHub:** [Sudhendra/pretrain-index](https://github.com/Sudhendra/pretrain-index) · **Codeberg Mirror:** [Sudhendra/pretrain-index](https://codeberg.org/Sudhendra/pretrain-index) · **Live Web UI & REST API:** [pretrainindex.org](https://pretrainindex.org) · **Remote MCP:** \`https://pretrainindex.org/mcp\`

A clean-room (**CC0-1.0**), Markdown-first knowledge base and typed lite-graph of foundation model pre-training techniques, milestone recipes, frontier lab hardware & methodology dossiers, symptom-driven playbooks, and open problems across all eras (1986–2026), scales (\`<500M\` speedruns to \`100B+\` frontier runs), and modalities.

## Dataset Snapshot

| Subset (\`config_name\`) | Rows | Description |
|---|---:|---|
| \`techniques\` | ${techniqueRows.length} | Clean-room technique specs across 27 categories with knobs, gotchas, Python snippets & 100-step smoke tests |
| \`observations\` | ${observationRows.length} | Schema-validated empirical observations with exact scale metadata, \`source_url\`, and \`locator\` |
| \`edges\` | ${edgeRows.length} | Typed lite-graph adjacency list (\`requires\`, \`synergizes_with\`, \`conflicts_with\`, \`evolved_from\`) |
| \`recipes\` | ${recipeRows.length} | End-to-end composed milestone pre-training stacks (2017 Transformer through 2026 frontier models) |
| \`labs\` | ${labRows.length} | Frontier lab hardware fleets, interconnects, failure ops & niche pre-training tricks with disclosure boundaries |
| \`lab_docs\` | ${labDocRows.length} | Modular per-model / cluster sub-dossiers under \`labs/<lab-id>/models/\` |
| \`playbooks\` | ${playbookRows.length} | Symptom-driven triage and engineering playbooks |
| \`open_problems\` | ${openProblemRows.length} | Active frontier open problems and expired-bottleneck hypotheses |
| \`sources\` | ${sourceRows.length} | Live-verified canonical primary sources (arXiv papers, peer-reviewed DOIs, open repos, official docs) |

## Quickstart (Python)

\`\`\`python
from datasets import load_dataset

techniques = load_dataset("Sudhendra/pretrain-index", "techniques", split="train")
observations = load_dataset("Sudhendra/pretrain-index", "observations", split="train")
edges = load_dataset("Sudhendra/pretrain-index", "edges", split="train")
labs = load_dataset("Sudhendra/pretrain-index", "labs", split="train")
\`\`\`

## Provenance & Epistemic Hygiene

- Every technique, observation, recipe, and frontier lab dossier cites publicly accessible primary literature (verified live via \`npm run verify:sources\`).
- Claims are explicitly separated into \`T1_replicated_ablation\`, \`T2_single_ablation\`, \`T3_production_adopted\`, \`T4_practitioner_lore\`, and \`T5_hypothesis_untested\`.
- All prose and reference snippets are authored clean-room under **CC0-1.0** (public domain dedication). See \`CITATION.cff\` and \`SOURCES.md\` for full attribution.
`;

  writeFileSync(resolve(outDir, "README.md"), datasetCard, "utf8");

  console.log(
    `Exported HF dataset to ${outDir}: ${techniqueRows.length} techniques, ${observationRows.length} observations, ${edgeRows.length} edges, ${recipeRows.length} recipes, ${labRows.length} labs (+${labDocRows.length} sub-docs), ${sourceRows.length} sources.`,
  );
}

main();
