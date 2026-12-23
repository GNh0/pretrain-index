#!/usr/bin/env node
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { parseArgs } from "node:util";
import { buildCatalog, DB_PATH, STATIC_DIR } from "./build.ts";
import { CatalogDB } from "./db.ts";
import { validateCorpus } from "./parser.ts";
import { FilterError, normalizeFilters, parseSelection } from "./filters.ts";
import { notFound } from "./retrieval.ts";

const CLI_OPTIONS = {
  help: { type: "boolean", short: "h", default: false },
  json: { type: "boolean", default: false },
  backend: { type: "string" },
  category: { type: "string", multiple: true },
  "exclude-categories": { type: "string", multiple: true },
  "exclude-ids": { type: "string", multiple: true },
  "diverse-categories": { type: "boolean" },
  "blast-radius": { type: "string", multiple: true },
  "exclude-blast-radius": { type: "string", multiple: true },
  "step-overhead": { type: "string" },
  "budget-mode": { type: "string" },
  modality: { type: "string" },
  scale: { type: "string" },
  axis: { type: "string" },
  tier: { type: "string" },
  verdict: { type: "string" },
  symptom: { type: "string" },
  limit: { type: "string" },
  offset: { type: "string" },
  accelerator: { type: "string" },
  openness: { type: "string" },
} as const;

let parsed: ReturnType<typeof parseArgs<{ options: typeof CLI_OPTIONS; allowPositionals: true }>>;
try {
  parsed = parseArgs({
    args: process.argv.slice(2),
    options: CLI_OPTIONS,
    allowPositionals: true,
  });
} catch (err) {
  console.error(err instanceof Error ? err.message : String(err));
  process.exit(1);
}

const [cmd, ...positionals] = parsed.positionals;
const flags = parsed.values;
const asJson = flags.json;

function parseIntegerFlag(name: string, raw: string | undefined, min: number): number | undefined {
  if (raw === undefined) return undefined;
  const trimmed = raw.trim();
  const value = Number(trimmed);
  if (!trimmed || !Number.isInteger(value) || value < min) {
    const expectation = min === 1 ? "a positive integer" : "a non-negative integer";
    console.error(`Invalid --${name} value "${raw}": expected ${expectation}.`);
    process.exit(1);
  }
  return value;
}

function printHelp() {
  console.log(`pretrain-index CLI — agent-optimized pre-training lookup & lite-graph tool

Usage:
  pretrain-index search [query] [--backend B] [--category C] [--modality M] [--scale S] [--axis A] [--tier T] [--symptom Y] [--json]
    [--blast-radius ID] [--step-overhead ID]
  pretrain-index get <id> [--json]
  pretrain-index diagnose <symptom> [--scale S] [--json]
  pretrain-index check-stack <id1> [id2 ...] [--backend B] [--scale S] [--json]
  pretrain-index recommend [--scale S] [--backend B] [--modality M] [--axis A] [--symptom Y] [--limit N] [--json]
    [--category IDs] [--exclude-categories IDs] [--blast-radius IDs] [--exclude-blast-radius IDs]
    [--exclude-ids IDs] [--diverse-categories]
    [--step-overhead ID] [--budget-mode balanced|wall-clock|isoflop]
    Use commas or repeat a flag for multiple IDs. Backends accept IDs or accelerator names.
  pretrain-index lineage <id> [--json]
  pretrain-index diff-recipes <recipe-a> <recipe-b> [--json]
  pretrain-index labs [query] [--accelerator A] [--openness O] [--json]
  pretrain-index lab <id> [--json]
  pretrain-index manifest
  pretrain-index validate [--json]
  pretrain-index build`);
}

if (!cmd || flags.help) {
  printHelp();
  process.exit(0);
}

if (cmd === "validate") {
  const { corpus, errors, warnings } = validateCorpus();
  if (asJson) {
    console.log(JSON.stringify({ ok: errors.length === 0, errors, warnings, techniques: corpus.techniques.length }, null, 2));
  } else {
    console.log(`Techniques: ${corpus.techniques.length} | Errors: ${errors.length} | Warnings: ${warnings.length}`);
    for (const e of errors) console.error(`ERROR ${e.file} [${e.field ?? ""}]: ${e.message}`);
    for (const w of warnings) console.warn(`WARN  ${w.file} [${w.field ?? ""}]: ${w.message}`);
  }
  process.exit(errors.length === 0 ? 0 : 1);
}

if (cmd === "build") {
  const stats = buildCatalog();
  console.log(JSON.stringify(stats, null, 2));
  process.exit(0);
}

if (cmd === "manifest") {
  console.log(readFileSync(resolve(STATIC_DIR, "manifest.json"), "utf8"));
  process.exit(0);
}

const db = new CatalogDB(DB_PATH);
try {
  const { applied_filters: setup, ...info } = normalizeFilters({
    backend: flags.backend,
    category: flags.category && parseSelection(flags.category),
    blast_radius: flags["blast-radius"] && parseSelection(flags["blast-radius"]),
    step_overhead: flags["step-overhead"],
    ...(cmd === "search" && { tier: flags.tier, verdict: flags.verdict }),
    ...(cmd === "recommend" && {
      budget_mode: flags["budget-mode"],
      exclude_ids: flags["exclude-ids"] && parseSelection(flags["exclude-ids"]),
      diverse_categories: flags["diverse-categories"],
      exclude_blast_radius: flags["exclude-blast-radius"] && parseSelection(flags["exclude-blast-radius"]),
      exclude_categories: flags["exclude-categories"] && parseSelection(flags["exclude-categories"]),
    }),
    modality: flags.modality,
    scale: flags.scale,
    axis: flags.axis,
    symptom: flags.symptom,
    limit: parseIntegerFlag("limit", flags.limit, 1),
  }, db.taxonomy);
  if (cmd === "recommend") {
    console.log(JSON.stringify({ ...db.recommendForSetup(setup), ...info }, null, 2));
  } else if (cmd === "search") {
    const q = positionals.join(" ").trim() || undefined;
    const res = db.searchTechniques({
      q,
      ...setup,
      offset: parseIntegerFlag("offset", flags.offset, 0) ?? 0,
    });
    if (asJson) {
      console.log(JSON.stringify({ ...res, ...info }, null, 2));
    } else {
      console.log(`Found ${res.total} technique(s):\n`);
      for (const t of res.items) {
        const tierShort = t.evidence_tier.split("_")[0];
        console.log(`- ${t.id}  [${t.era} | ${tierShort} | ${t.scaling_verdict} | ${t.category} | ${t.hardware_backends.join(", ")}]`);
        console.log(`  ${t.name} — ${t.summary}`);
      }
    }
  } else if (cmd === "get") {
    const id = positionals[0];
    if (!id) {
      console.error("Missing technique id");
      process.exit(1);
    }
    const item = db.getTechnique(id);
    if (!item) {
      console.error(notFound(db, "techniques", id));
      process.exit(1);
    }
    if (asJson) {
      console.log(JSON.stringify(item, null, 2));
    } else {
      console.log(`# ${item.name} (${item.id})`);
      console.log(`Category: ${item.category} | Era: ${item.era} | Tier: ${item.evidence_tier} | Verdict: ${item.scaling_verdict}`);
      console.log(`Backends: ${item.hardware_backends.join(", ")}`);
      console.log(`Modalities: ${item.modalities.join(", ")} | Optimizes: ${item.optimizes.join(", ")}`);
      console.log(`\n${item.summary}\n`);
      if (item.neighborhood.outgoing.length || item.neighborhood.incoming.length) {
        console.log("## Lite-Graph 1-Hop Neighborhood");
        for (const e of item.neighborhood.outgoing) console.log(`  -> ${e.rel} -> ${e.id} (${e.name})`);
        for (const e of item.neighborhood.incoming) console.log(`  <- ${e.rel} <- ${e.id} (${e.name})`);
        console.log("");
      }
      console.log(item.body);
    }
  } else if (cmd === "diagnose") {
    const symptom = positionals[0];
    if (!symptom) {
      console.error("Missing symptom id (e.g. loss-spike)");
      process.exit(1);
    }
    const res = db.diagnoseSymptom(symptom, setup.scale);
    if (asJson) {
      console.log(JSON.stringify({ ...res, ...info }, null, 2));
    } else {
      console.log(`Symptom: ${res.symptom} (scale: ${res.scale})`);
      console.log(`\nPlaybooks (${res.playbooks.length}):`);
      for (const p of res.playbooks) console.log(`  * ${p.id}: ${p.name} — ${p.summary}`);
      console.log(`\nRanked Interventions (${res.interventions.length}):`);
      for (const t of res.interventions) {
        console.log(`  - ${t.id} [${t.evidence_tier.split("_")[0]} | ${t.blast_radius} | ${t.scaling_verdict}]: ${t.name}`);
      }
    }
  } else if (cmd === "check-stack") {
    const ids = positionals.flatMap((a) => a.split(",")).filter(Boolean);
    const res = db.checkStack(ids, setup.backend, setup.scale);
    console.log(JSON.stringify({ ...res, ...info }, null, 2));
  } else if (cmd === "lineage") {
    const id = positionals[0];
    if (!id) {
      console.error("Missing technique id");
      process.exit(1);
    }
    const res = db.traceLineage(id);
    if (!res) {
      console.error(notFound(db, "techniques", id));
      process.exit(1);
    }
    console.log(JSON.stringify(res, null, 2));
  } else if (cmd === "diff-recipes") {
    const [a, b] = positionals;
    if (!a || !b) {
      console.error("Provide two recipe ids: diff-recipes <a-id> <b-id>");
      process.exit(1);
    }
    const res = db.diffRecipes(a, b);
    if (!res) {
      console.error(`Recipe "${a}" or "${b}" not found.`);
      process.exit(1);
    }
    console.log(JSON.stringify(res, null, 2));
  } else if (cmd === "labs") {
    const q = positionals.join(" ").trim() || undefined;
    const labs = db.listLabs({ q, accelerator: flags.accelerator, openness: flags.openness });
    if (asJson) {
      console.log(JSON.stringify({ items: labs }, null, 2));
    } else {
      console.log(`Found ${labs.length} frontier lab dossier(s):\n`);
      for (const l of labs) {
        console.log(`- ${l.id}  [${l.openness} | ${l.region} | ${l.primary_accelerators.join(", ")}]`);
        console.log(`  ${l.name} — ${l.summary}`);
      }
    }
  } else if (cmd === "lab") {
    const id = positionals[0];
    if (!id) {
      console.error("Missing lab id (e.g. deepseek, google-deepmind, anthropic)");
      process.exit(1);
    }
    const lab = db.getLab(id);
    if (!lab) {
      console.error(notFound(db, "labs", id));
      process.exit(1);
    }
    if (asJson) {
      console.log(JSON.stringify(lab, null, 2));
    } else {
      console.log(`# ${lab.name} (${lab.id})`);
      console.log(`Region: ${lab.region} | Openness: ${lab.openness} | Accelerators: ${lab.primary_accelerators.join(", ")}`);
      console.log(`\n${lab.summary}\n`);
      console.log("## Hardware Fleet");
      for (const h of lab.hardware_fleet) {
        console.log(`  - ${h.cluster_or_fleet}: ${h.accelerators} (${h.scale}) | ${h.interconnect} [${h.evidence_tier.split("_")[0]}]`);
      }
      console.log(`\nSignature Techniques: ${lab.signature_techniques.join(", ")}\n`);
      console.log(lab.body);
    }
  } else {
    printHelp();
    process.exit(1);
  }
} catch (error) {
  if (!(error instanceof FilterError)) throw error;
  console.error(error.message);
  process.exitCode = 1;
} finally {
  db.close();
}
