import { mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { createRequire } from "node:module";
import { DatabaseSync } from "node:sqlite";
import { pathToFileURL } from "node:url";
import { validateCorpus } from "./parser.ts";
import { loadTaxonomy, ROOT_DIR } from "./schema.ts";

export const GENERATED_DIR = resolve(ROOT_DIR, ".generated");
export const STATIC_DIR = resolve(GENERATED_DIR, "static");
export const DB_PATH = resolve(GENERATED_DIR, "catalog.sqlite");
export const WORKER_BUNDLE_PATH = resolve(GENERATED_DIR, "worker-bundle.json");

function canonicalizeUrl(raw: string): string {
  try {
    const u = new URL(raw);
    u.hash = "";
    // Normalize arXiv version suffixes & pdf/abs links to canonical abs URL
    const arxivMatch = u.pathname.match(/^\/(?:abs|pdf)\/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?$/);
    if (u.hostname.endsWith("arxiv.org") && arxivMatch) {
      return `https://arxiv.org/abs/${arxivMatch[1]}`;
    }
    return u.toString().replace(/\/$/, "");
  } catch {
    return raw.trim();
  }
}

export function buildCatalog(rootDir: string = ROOT_DIR) {
  const taxonomy = loadTaxonomy();
  const { corpus, errors, warnings } = validateCorpus(rootDir);

  if (errors.length > 0) {
    for (const e of errors) {
      console.error(`ERROR ${e.file}${e.field ? ` [${e.field}]` : ""}: ${e.message}`);
    }
    throw new Error(`Refusing to build catalog: ${errors.length} validation error(s).`);
  }

  mkdirSync(GENERATED_DIR, { recursive: true });
  mkdirSync(STATIC_DIR, { recursive: true });

  const tmpSuffix = `${process.pid}.${Date.now()}.${Math.random().toString(36).slice(2, 8)}`;
  const atomicWriteFileSync = (targetPath: string, content: string) => {
    const tmpFile = `${targetPath}.${tmpSuffix}.tmp`;
    try {
      writeFileSync(tmpFile, content);
      renameSync(tmpFile, targetPath);
    } catch (err) {
      rmSync(tmpFile, { force: true });
      throw err;
    }
  };

  const tmpPath = `${DB_PATH}.${tmpSuffix}.tmp`;
  rmSync(tmpPath, { force: true });

  const db = new DatabaseSync(tmpPath);
  try {
    db.exec(`
      PRAGMA foreign_keys = ON;
      PRAGMA journal_mode = OFF;
      PRAGMA synchronous = OFF;

      CREATE TABLE techniques (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        category TEXT NOT NULL COLLATE NOCASE,
        era INTEGER NOT NULL,
        summary TEXT NOT NULL,
        evidence_tier TEXT NOT NULL,
        scaling_verdict TEXT NOT NULL,
        blast_radius TEXT NOT NULL,
        rel_path TEXT NOT NULL,
        metadata TEXT NOT NULL CHECK (json_valid(metadata)),
        body TEXT NOT NULL,
        step_overhead TEXT GENERATED ALWAYS AS (json_extract(metadata, '$.step_overhead')) VIRTUAL,
        hardware_backends TEXT GENERATED ALWAYS AS (json_extract(metadata, '$.hardware_backends')) VIRTUAL
      );
      CREATE INDEX idx_tech_category ON techniques(category);
      CREATE INDEX idx_tech_era ON techniques(era);
      CREATE INDEX idx_tech_tier ON techniques(evidence_tier);
      CREATE INDEX idx_tech_verdict ON techniques(scaling_verdict);

      CREATE TABLE technique_tags (
        technique_id TEXT NOT NULL REFERENCES techniques(id),
        kind TEXT NOT NULL,
        tag TEXT NOT NULL COLLATE NOCASE,
        PRIMARY KEY (technique_id, kind, tag)
      );
      CREATE INDEX idx_tags_lookup ON technique_tags(kind, tag);

      CREATE TABLE edges (
        src_id TEXT NOT NULL REFERENCES techniques(id),
        rel TEXT NOT NULL CHECK (rel IN ('requires', 'synergizes_with', 'conflicts_with', 'evolved_from')),
        dst_id TEXT NOT NULL REFERENCES techniques(id),
        PRIMARY KEY (src_id, rel, dst_id)
      );
      CREATE INDEX idx_edges_src ON edges(src_id, rel);
      CREATE INDEX idx_edges_dst ON edges(dst_id, rel);

      CREATE TABLE sources (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        kind TEXT NOT NULL,
        host TEXT NOT NULL
      );

      CREATE TABLE technique_sources (
        technique_id TEXT NOT NULL REFERENCES techniques(id),
        source_id TEXT NOT NULL REFERENCES sources(id),
        PRIMARY KEY (technique_id, source_id)
      );
      CREATE INDEX idx_ts_source ON technique_sources(source_id);

      CREATE TABLE recipes (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        year INTEGER NOT NULL,
        scale_regime TEXT NOT NULL,
        params_total TEXT NOT NULL,
        params_active TEXT NOT NULL,
        tokens TEXT NOT NULL,
        summary TEXT NOT NULL,
        metadata TEXT NOT NULL CHECK (json_valid(metadata)),
        body TEXT NOT NULL
      );

      CREATE TABLE recipe_techniques (
        recipe_id TEXT NOT NULL REFERENCES recipes(id),
        technique_id TEXT NOT NULL REFERENCES techniques(id),
        PRIMARY KEY (recipe_id, technique_id)
      );

      CREATE TABLE recipe_sources (
        recipe_id TEXT NOT NULL REFERENCES recipes(id),
        source_id TEXT NOT NULL REFERENCES sources(id),
        PRIMARY KEY (recipe_id, source_id)
      );
      CREATE INDEX idx_rs_source ON recipe_sources(source_id);

      CREATE TABLE playbooks (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        summary TEXT NOT NULL,
        metadata TEXT NOT NULL CHECK (json_valid(metadata)),
        body TEXT NOT NULL
      );

      CREATE TABLE playbook_symptoms (
        playbook_id TEXT NOT NULL REFERENCES playbooks(id),
        symptom TEXT NOT NULL,
        PRIMARY KEY (playbook_id, symptom)
      );

      CREATE TABLE playbook_techniques (
        playbook_id TEXT NOT NULL REFERENCES playbooks(id),
        technique_id TEXT NOT NULL REFERENCES techniques(id),
        PRIMARY KEY (playbook_id, technique_id)
      );

      CREATE TABLE open_problems (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        status TEXT NOT NULL,
        summary TEXT NOT NULL,
        metadata TEXT NOT NULL CHECK (json_valid(metadata)),
        body TEXT NOT NULL
      );

      CREATE TABLE open_problem_techniques (
        problem_id TEXT NOT NULL REFERENCES open_problems(id),
        technique_id TEXT NOT NULL REFERENCES techniques(id),
        PRIMARY KEY (problem_id, technique_id)
      );

      CREATE TABLE labs (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        region TEXT NOT NULL,
        openness TEXT NOT NULL,
        summary TEXT NOT NULL,
        rel_path TEXT NOT NULL,
        metadata TEXT NOT NULL CHECK (json_valid(metadata)),
        body TEXT NOT NULL
      );

      CREATE TABLE lab_techniques (
        lab_id TEXT NOT NULL REFERENCES labs(id),
        technique_id TEXT NOT NULL REFERENCES techniques(id),
        PRIMARY KEY (lab_id, technique_id)
      );

      CREATE TABLE lab_recipes (
        lab_id TEXT NOT NULL REFERENCES labs(id),
        recipe_id TEXT NOT NULL REFERENCES recipes(id),
        PRIMARY KEY (lab_id, recipe_id)
      );

      CREATE TABLE lab_sources (
        lab_id TEXT NOT NULL REFERENCES labs(id),
        source_id TEXT NOT NULL REFERENCES sources(id),
        PRIMARY KEY (lab_id, source_id)
      );
      CREATE INDEX idx_ls_source ON lab_sources(source_id);

      CREATE TABLE lab_docs (
        lab_id TEXT NOT NULL REFERENCES labs(id),
        doc_id TEXT NOT NULL,
        kind TEXT NOT NULL,
        title TEXT NOT NULL,
        year INTEGER,
        summary TEXT NOT NULL,
        rel_path TEXT NOT NULL,
        metadata TEXT NOT NULL CHECK (json_valid(metadata)),
        body TEXT NOT NULL,
        PRIMARY KEY (lab_id, doc_id)
      );
      CREATE INDEX idx_lab_docs_lab ON lab_docs(lab_id);

      CREATE VIRTUAL TABLE technique_fts USING fts5(
        id UNINDEXED,
        name,
        summary,
        tags,
        body,
        tokenize = 'porter unicode61 remove_diacritics 2'
      );

      BEGIN;
    `);

    const insTech = db.prepare(
      `INSERT INTO techniques VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    );
    const insTag = db.prepare(
      `INSERT OR IGNORE INTO technique_tags VALUES (?, ?, ?)`,
    );
    const insEdge = db.prepare(
      `INSERT OR IGNORE INTO edges VALUES (?, ?, ?)`,
    );
    const insSource = db.prepare(
      `INSERT OR IGNORE INTO sources VALUES (?, ?, ?, ?)`,
    );
    const insTechSource = db.prepare(
      `INSERT OR IGNORE INTO technique_sources VALUES (?, ?)`,
    );
    const insFts = db.prepare(
      `INSERT INTO technique_fts VALUES (?, ?, ?, ?, ?)`,
    );

    const graphNodes: Array<Record<string, unknown>> = [];
    const graphEdges: Array<{ src: string; rel: string; dst: string }> = [];
    const indexLines: string[] = [];

    // First pass: insert all techniques so foreign keys for edges work
    for (const entry of corpus.techniques) {
      const m = entry.meta;
      insTech.run(
        m.id,
        m.name,
        m.category,
        m.era,
        m.summary,
        m.evidence_tier,
        m.scaling_verdict,
        m.blast_radius ?? "unspecified",
        entry.relPath,
        JSON.stringify(m),
        entry.body,
      );

      const addTags = (kind: string, values: string[]) => {
        for (const v of values) insTag.run(m.id, kind, v);
      };
      addTags("backend", m.hardware_backends);
      addTags("modality", m.modalities);
      addTags("axis", m.optimizes);
      addTags("tradeoff", m.trades_off);
      addTags("scale_regime", m.scale_regimes);
      addTags("symptom", m.symptoms_addressed);
      addTags("secondary_category", m.secondary_categories);
      addTags("alias", m.aliases);

      const tagText = [
        m.id,
        m.category,
        ...m.secondary_categories,
        ...m.aliases,
        ...m.hardware_backends,
        ...m.modalities,
        ...m.optimizes,
        ...m.scale_regimes,
        ...m.symptoms_addressed,
        m.evidence_tier,
        m.scaling_verdict,
      ].join(" ");
      insFts.run(m.id, m.name, m.summary, tagText, entry.body);

      const allSources = [
        ...m.sources,
        ...m.observations.map((o) => ({ title: o.source_label, url: o.source_url, kind: "paper" as const })),
      ];
      for (const s of allSources) {
        const cid = canonicalizeUrl(s.url);
        let host = "external";
        try {
          host = new URL(cid).hostname.replace(/^www\./, "");
        } catch {
          // keep fallback
        }
        insSource.run(cid, s.title, s.kind, host);
        insTechSource.run(m.id, cid);
      }

      graphNodes.push({
        id: m.id,
        name: m.name,
        category: m.category,
        era: m.era,
        evidence_tier: m.evidence_tier,
        scaling_verdict: m.scaling_verdict,
        optimizes: m.optimizes,
        hardware_backends: m.hardware_backends,
        modalities: m.modalities,
        scale_regimes: m.scale_regimes,
      });

      indexLines.push(
        JSON.stringify({
          id: m.id,
          name: m.name,
          category: m.category,
          era: m.era,
          summary: m.summary,
          modalities: m.modalities,
          hardware_backends: m.hardware_backends,
          optimizes: m.optimizes,
          trades_off: m.trades_off,
          scale_regimes: m.scale_regimes,
          scaling_verdict: m.scaling_verdict,
          evidence_tier: m.evidence_tier,
          blast_radius: m.blast_radius ?? null,
          step_overhead: m.step_overhead,
          symptoms_addressed: m.symptoms_addressed,
          edges: m.edges,
          observation_count: m.observations.length,
          path: entry.relPath,
        }),
      );
    }

    // Second pass: insert lite-graph edges
    for (const entry of corpus.techniques) {
      const m = entry.meta;
      for (const rel of ["requires", "synergizes_with", "conflicts_with", "evolved_from"] as const) {
        for (const dst of m.edges[rel]) {
          insEdge.run(m.id, rel, dst);
          graphEdges.push({ src: m.id, rel, dst });
        }
      }
    }

    // Recipes
    const insRecipe = db.prepare(`INSERT INTO recipes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`);
    const insRecipeTech = db.prepare(`INSERT OR IGNORE INTO recipe_techniques VALUES (?, ?)`);
    const insRecipeSource = db.prepare(`INSERT OR IGNORE INTO recipe_sources VALUES (?, ?)`);
    for (const r of corpus.recipes) {
      const m = r.meta;
      insRecipe.run(
        m.id,
        m.name,
        m.year,
        m.scale_regime,
        m.params_total,
        m.params_active ?? m.params_total,
        m.tokens,
        m.summary,
        JSON.stringify(m),
        r.body,
      );
      for (const tid of m.techniques) insRecipeTech.run(m.id, tid);
      for (const s of m.sources) {
        const cid = canonicalizeUrl(s.url);
        let host = "external";
        try {
          host = new URL(cid).hostname.replace(/^www\./, "");
        } catch {
          // keep fallback
        }
        insSource.run(cid, s.title, s.kind, host);
        insRecipeSource.run(m.id, cid);
      }
    }

    // Playbooks
    const insPlaybook = db.prepare(`INSERT INTO playbooks VALUES (?, ?, ?, ?, ?)`);
    const insPbSymp = db.prepare(`INSERT OR IGNORE INTO playbook_symptoms VALUES (?, ?)`);
    const insPbTech = db.prepare(`INSERT OR IGNORE INTO playbook_techniques VALUES (?, ?)`);
    for (const p of corpus.playbooks) {
      const m = p.meta;
      insPlaybook.run(m.id, m.name, m.summary, JSON.stringify(m), p.body);
      for (const s of m.symptoms) insPbSymp.run(m.id, s);
      for (const tid of m.techniques) insPbTech.run(m.id, tid);
    }

    // Open Problems
    const insOp = db.prepare(`INSERT INTO open_problems VALUES (?, ?, ?, ?, ?, ?)`);
    const insOpTech = db.prepare(`INSERT OR IGNORE INTO open_problem_techniques VALUES (?, ?)`);
    for (const op of corpus.openProblems) {
      const m = op.meta;
      insOp.run(m.id, m.name, m.status, m.summary, JSON.stringify(m), op.body);
      for (const tid of m.related_techniques) insOpTech.run(m.id, tid);
    }

    // Frontier Labs
    const insLab = db.prepare(`INSERT INTO labs VALUES (?, ?, ?, ?, ?, ?, ?, ?)`);
    const insLabTech = db.prepare(`INSERT OR IGNORE INTO lab_techniques VALUES (?, ?)`);
    const insLabRecipe = db.prepare(`INSERT OR IGNORE INTO lab_recipes VALUES (?, ?)`);
    const insLabSource = db.prepare(`INSERT OR IGNORE INTO lab_sources VALUES (?, ?)`);
    const insLabDoc = db.prepare(`INSERT INTO lab_docs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`);
    for (const lab of corpus.labs) {
      const m = lab.meta;
      insLab.run(m.id, m.name, m.region, m.openness, m.summary, lab.relPath, JSON.stringify(m), lab.body);
      for (const tid of m.signature_techniques) insLabTech.run(m.id, tid);
      for (const rid of m.recipes) insLabRecipe.run(m.id, rid);
      for (const s of m.sources) {
        const cid = canonicalizeUrl(s.url);
        let host = "external";
        try {
          host = new URL(cid).hostname.replace(/^www\./, "");
        } catch {
          // keep fallback
        }
        insSource.run(cid, s.title, s.kind, host);
        insLabSource.run(m.id, cid);
      }
    }
    for (const doc of corpus.labDocs) {
      const m = doc.meta;
      insLabDoc.run(m.lab, m.id, m.kind, m.title, m.year ?? null, m.summary, doc.relPath, JSON.stringify(m), doc.body);
      for (const tid of m.techniques) insLabTech.run(m.lab, tid);
      for (const s of m.sources) {
        const cid = canonicalizeUrl(s.url);
        let host = "external";
        try {
          host = new URL(cid).hostname.replace(/^www\./, "");
        } catch {
          // keep fallback
        }
        insSource.run(cid, s.title, s.kind, host);
        insLabSource.run(m.lab, cid);
      }
    }

    db.exec("COMMIT;");

    // Build static agent fast-path artifacts
    const catCounts = Object.fromEntries(
      taxonomy.categories.map((c) => [
        c.id,
        corpus.techniques.filter((t) => t.meta.category === c.id).length,
      ]),
    );
    const sourceCountRow = db.prepare("SELECT COUNT(*) as n FROM sources").get() as { n: number };

    const manifest = {
      name: "pretrain-index",
      version: taxonomy.version,
      built_at: new Date().toISOString(),
      counts: {
        techniques: corpus.techniques.length,
        edges: graphEdges.length,
        recipes: corpus.recipes.length,
        playbooks: corpus.playbooks.length,
        open_problems: corpus.openProblems.length,
        labs: corpus.labs.length,
        lab_docs: corpus.labDocs.length,
        sources: sourceCountRow.n,
      },
      category_counts: catCounts,
      taxonomy,
    };

    const manifestJson = JSON.stringify(manifest, null, 2);
    const indexJsonl = indexLines.join("\n") + (indexLines.length ? "\n" : "");
    const graphJson = JSON.stringify({ version: taxonomy.version, nodes: graphNodes, edges: graphEdges }, null, 2);

    atomicWriteFileSync(resolve(STATIC_DIR, "manifest.json"), manifestJson);
    atomicWriteFileSync(resolve(STATIC_DIR, "index.jsonl"), indexJsonl);
    atomicWriteFileSync(resolve(STATIC_DIR, "graph.json"), graphJson);

    const llmsTxt = `# pretrain-index
> A Markdown-first, agent-optimized index and lite-graph of foundation model pre-training techniques across all eras, scales, and modalities.

## Corpus Snapshot
- Techniques: ${corpus.techniques.length}
- Lite-Graph Edges: ${graphEdges.length}
- Composed Recipes: ${corpus.recipes.length}
- Frontier Lab Dossiers: ${corpus.labs.length}
- Diagnostic Playbooks: ${corpus.playbooks.length}
- Open Problems: ${corpus.openProblems.length}
- Canonical Sources: ${sourceCountRow.n}

## Fast Agent Endpoints
- [Agent Playbook](/AGENTS.md): Full instructions for querying, hill-climbing, innovating, and contributing.
- [MCP Streamable HTTP](/mcp): Model Context Protocol endpoint (15 read-only tools + 3 resources; also available locally via \`npm run mcp\`).
- [Scalar OpenAPI 3.1 Docs](/docs/): Interactive API reference.
- [Manifest JSON](/api/v1/manifest.json): Full taxonomy, enums, and live corpus counts.
- [Compact Index JSONL](/api/v1/index.jsonl): 1-line-per-technique bulk stream for fast scanning.
- [Lite-Graph JSON](/api/v1/graph.json): Full typed adjacency list (requires, synergizes_with, conflicts_with, evolved_from).
- [Search API](/api/v1/techniques): Ranked alias search + multi-facet filter (backend, category, modality, scale, axis, tier, symptom).
- [Frontier Labs & Hardware Fleets](/api/v1/labs): Lab-by-lab pre-training dossiers, accelerator topologies, interconnects, and signature techniques.
- [Recommend a stack](/api/v1/recommend): Filter by scale, backend, modality, axis, symptom, category, blast_radius and step_overhead. Use budget_mode=wall-clock to favor lower step costs.
- [Stack Conflict Check](/api/v1/graph/check): Check proposed technique combinations for conflicts & missing prerequisites.
- [Symptom Diagnosis](/api/v1/diagnose/loss-spike): Ranked interventions & playbooks for live training failures.
- [Recipe Diff](/api/v1/recipes): Compare composed training stacks across eras and scales.
`;
    atomicWriteFileSync(resolve(STATIC_DIR, "llms.txt"), llmsTxt);

    // Emit self-contained Worker bundle for zero-cold-start Cloudflare Workers edge deployment
    const sourceRowsRaw = db
      .prepare(
        `SELECT s.id as url, s.title, s.kind, s.host,
                COUNT(DISTINCT ts.technique_id) as technique_count,
                GROUP_CONCAT(DISTINCT ts.technique_id) as tech_ids_csv,
                GROUP_CONCAT(DISTINCT rs.recipe_id) as recipe_ids_csv,
                GROUP_CONCAT(DISTINCT ls.lab_id) as lab_ids_csv
         FROM sources s
         LEFT JOIN technique_sources ts ON ts.source_id = s.id
         LEFT JOIN recipe_sources rs ON rs.source_id = s.id
         LEFT JOIN lab_sources ls ON ls.source_id = s.id
         GROUP BY s.id
         ORDER BY technique_count DESC, s.title ASC`,
      )
      .all() as Array<{
      url: string;
      title: string;
      kind: string;
      host: string;
      technique_count: number;
      tech_ids_csv: string | null;
      recipe_ids_csv: string | null;
      lab_ids_csv: string | null;
    }>;

    const sourceRows = sourceRowsRaw.map((row) => ({
      url: row.url,
      title: row.title,
      kind: row.kind,
      host: row.host,
      technique_count: row.technique_count,
      technique_ids: row.tech_ids_csv ? row.tech_ids_csv.split(",").sort() : [],
      recipe_ids: row.recipe_ids_csv ? row.recipe_ids_csv.split(",").sort() : [],
      lab_ids: row.lab_ids_csv ? row.lab_ids_csv.split(",").sort() : [],
    }));

    const webDir = resolve(rootDir, "web");
    const webFiles: Array<[string, string]> = [
      ["index.html", "text/html; charset=utf-8"],
      ["styles.css", "text/css; charset=utf-8"],
      ["app.js", "text/javascript; charset=utf-8"],
      ["favicon.svg", "image/svg+xml"],
    ];
    const webAssets: Record<string, { content: string; contentType: string }> = {};
    for (const [file, contentType] of webFiles) {
      webAssets[file] = {
        content: readFileSync(resolve(webDir, file), "utf8"),
        contentType,
      };
    }

    // Compile the same dependency-free search engine for the static workbench.
    const ts: typeof import("typescript") = createRequire(import.meta.url)("typescript");
    const engine = ts.transpileModule(readFileSync(resolve(ROOT_DIR, "src/search-scoring.ts"), "utf8"), {
      compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
    }).outputText;
    webAssets["search-scoring.js"] = { content: engine, contentType: "text/javascript; charset=utf-8" };
    atomicWriteFileSync(resolve(STATIC_DIR, "search-scoring.js"), engine);
    const searchText = Object.fromEntries(corpus.techniques.map(({ meta, body }) => [
      meta.id, { aliases: meta.aliases, body },
    ]));
    atomicWriteFileSync(resolve(STATIC_DIR, "search-text.json"), JSON.stringify(searchText));

    const workerBundle = {
      techniques: corpus.techniques.map((t) => ({
        rel_path: t.relPath,
        meta: t.meta,
        body: t.body,
      })),
      edges: graphEdges,
      recipes: corpus.recipes.map((r) => ({ meta: r.meta, body: r.body })),
      playbooks: corpus.playbooks.map((p) => ({ meta: p.meta, body: p.body })),
      openProblems: corpus.openProblems.map((op) => ({ meta: op.meta, body: op.body })),
      labs: corpus.labs.map((l) => ({ rel_path: l.relPath, meta: l.meta, body: l.body })),
      labDocs: corpus.labDocs.map((d) => ({ rel_path: d.relPath, meta: d.meta, body: d.body })),
      sources: sourceRows,
      staticAssets: {
        agentsMd: readFileSync(resolve(rootDir, "AGENTS.md"), "utf8"),
        llmsTxt,
        manifestJson,
        indexJsonl,
        graphJson,
        web: webAssets,
      },
    };
    atomicWriteFileSync(WORKER_BUNDLE_PATH, JSON.stringify(workerBundle));
  } catch (err) {
    try {
      db.close();
    } catch {}
    rmSync(tmpPath, { force: true });
    throw err;
  }

  db.close();
  renameSync(tmpPath, DB_PATH);
  return {
    techniques: corpus.techniques.length,
    recipes: corpus.recipes.length,
    playbooks: corpus.playbooks.length,
    openProblems: corpus.openProblems.length,
    labs: corpus.labs.length,
    labDocs: corpus.labDocs.length,
    warnings: warnings.length,
  };
}

// Run when invoked directly via `tsx src/build.ts`
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const stats = buildCatalog();
  console.log(
    `Built catalog.sqlite + static artifacts: ${stats.techniques} techniques, ${stats.recipes} recipes, ${stats.playbooks} playbooks, ${stats.openProblems} open problems, ${stats.labs} labs (+${stats.labDocs} sub-docs) (${stats.warnings} warning(s)).`,
  );
}
