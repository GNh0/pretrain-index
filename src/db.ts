import { TechniqueIndex, toCard } from "./search-scoring.ts";
import { existsSync } from "node:fs";
import { DatabaseSync } from "node:sqlite";
import { loadTaxonomy } from "./schema.ts";
import { DB_PATH } from "./build.ts";
import type {
  LabDocFrontmatter,
  LabFrontmatter,
  OpenProblemFrontmatter,
  PlaybookFrontmatter,
  RecipeFrontmatter,
  TechniqueFrontmatter,
} from "./schema.ts";
import {
  compareByName,
  compareLabDocs,
  compareRecipes,
  compareText,
  type CatalogStore,
  type Collection,
  type SearchParams,
  type SetupParams,
} from "./store.ts";

export type { SearchParams, TechniqueCard } from "./store.ts";

export class CatalogDB implements CatalogStore {
  private db: DatabaseSync;

  private index?: TechniqueIndex;

  // Catalog files are immutable snapshots. Read the cards once and load bodies
  // only for entries that survive the structured filters of a text query.
  private get techniques() {
    if (!this.index) {
      const rows = this.db.prepare("SELECT metadata FROM techniques").all() as { metadata: string }[];
      const metadata = rows.map(row => JSON.parse(row.metadata) as TechniqueFrontmatter);
      const aliases = new Map(metadata.map(m => [m.id, m.aliases]));
      const body = this.db.prepare("SELECT body FROM techniques WHERE id = ?");
      this.index = new TechniqueIndex(metadata.map(toCard), id => ({
        aliases: aliases.get(id)!,
        body: body.get(id)!.body as string,
      }));
    }
    return this.index;
  }

  constructor(dbPath: string = DB_PATH) {
    if (!existsSync(dbPath)) {
      throw new Error(`Catalog database not found at ${dbPath}. Run "npm run build" first.`);
    }
    this.db = new DatabaseSync(dbPath, { readOnly: true });
  }

  close() {
    this.db.close();
  }

  get taxonomy() { return loadTaxonomy(); }

  listIds(collection: Collection) {
    const queries = {
      techniques: "SELECT id FROM techniques",
      recipes: "SELECT id FROM recipes",
      labs: "SELECT id FROM labs",
      playbooks: "SELECT id FROM playbooks",
    };
    return this.db.prepare(queries[collection]).all().map(row => row.id as string);
  }

  searchTechniques(params: SearchParams) {
    return this.techniques.searchTechniques(params);
  }

  recommendForSetup(params: SetupParams) {
    return this.techniques.recommendForSetup(params);
  }

  getTechnique(id: string) {
    const row = this.db
      .prepare(`SELECT rel_path, metadata, body FROM techniques WHERE id = ?`)
      .get(id) as { rel_path: string; metadata: string; body: string } | undefined;
    if (!row) return null;

    const meta = JSON.parse(row.metadata) as TechniqueFrontmatter;
    const outgoing = this.db
      .prepare(
        `SELECT e.rel, e.dst_id as id, t.name, t.category, t.era, t.evidence_tier
         FROM edges e JOIN techniques t ON t.id = e.dst_id WHERE e.src_id = ?`,
      )
      .all(id) as Array<{ rel: string; id: string; name: string; category: string; era: number; evidence_tier: string }>;

    const incoming = this.db
      .prepare(
        `SELECT e.rel, e.src_id as id, t.name, t.category, t.era, t.evidence_tier
         FROM edges e JOIN techniques t ON t.id = e.src_id WHERE e.dst_id = ?`,
      )
      .all(id) as Array<{ rel: string; id: string; name: string; category: string; era: number; evidence_tier: string }>;

    const recipes = this.db
      .prepare(
        `SELECT r.id, r.name, r.year, r.scale_regime
         FROM recipe_techniques rt JOIN recipes r ON r.id = rt.recipe_id
         WHERE rt.technique_id = ? ORDER BY r.year DESC`,
      )
      .all(id) as Array<{ id: string; name: string; year: number; scale_regime: string }>;

    const sortEdges = (list: typeof outgoing) =>
      list.map((r) => ({ ...r })).sort((a, b) => compareText(a.rel, b.rel) || compareText(a.id, b.id));

    return {
      ...meta,
      rel_path: row.rel_path,
      body: row.body,
      neighborhood: { outgoing: sortEdges(outgoing), incoming: sortEdges(incoming) },
      used_in_recipes: recipes.map((r) => ({ ...r })).sort(compareRecipes),
    };
  }

  checkStack(ids: string[], backend?: string, scale?: string) {
    return this.techniques.checkStack(ids, backend, scale);
  }

  traceLineage(id: string) {
    const root = this.db
      .prepare(`SELECT id, name, category, era, evidence_tier FROM techniques WHERE id = ?`)
      .get(id) as { id: string; name: string; category: string; era: number; evidence_tier: string } | undefined;
    if (!root) return null;

    const walk = (direction: "upstream" | "downstream") => {
      const visited = new Set<string>([id]);
      const nodes: Array<{ id: string; name: string; category: string; era: number; depth: number }> = [];
      const links: Array<{ src: string; dst: string; rel: "evolved_from" }> = [];
      const queue: Array<{ cur: string; depth: number }> = [{ cur: id, depth: 0 }];

      while (queue.length > 0) {
        const { cur, depth } = queue.shift()!;
        if (depth >= 8) continue;
        const rows =
          direction === "upstream"
            ? (this.db
                .prepare(
                  `SELECT e.dst_id as next_id, t.name, t.category, t.era
                   FROM edges e JOIN techniques t ON t.id = e.dst_id
                   WHERE e.src_id = ? AND e.rel = 'evolved_from'`,
                )
                .all(cur) as Array<{ next_id: string; name: string; category: string; era: number }>)
            : (this.db
                .prepare(
                  `SELECT e.src_id as next_id, t.name, t.category, t.era
                   FROM edges e JOIN techniques t ON t.id = e.src_id
                   WHERE e.dst_id = ? AND e.rel = 'evolved_from'`,
                )
                .all(cur) as Array<{ next_id: string; name: string; category: string; era: number }>);

        rows.sort((a, b) => compareText(a.next_id, b.next_id));
        for (const r of rows) {
          links.push(
            direction === "upstream"
              ? { src: cur, dst: r.next_id, rel: "evolved_from" }
              : { src: r.next_id, dst: cur, rel: "evolved_from" },
          );
          if (!visited.has(r.next_id)) {
            visited.add(r.next_id);
            nodes.push({ id: r.next_id, name: r.name, category: r.category, era: r.era, depth: depth + 1 });
            queue.push({ cur: r.next_id, depth: depth + 1 });
          }
        }
      }
      return { nodes, links };
    };

    const upstream = walk("upstream");
    const downstream = walk("downstream");

    return {
      root: { ...root },
      ancestors: upstream.nodes.sort((a, b) => a.era - b.era || compareText(a.id, b.id)),
      descendants: downstream.nodes.sort((a, b) => a.era - b.era || compareText(a.id, b.id)),
      links: [...upstream.links, ...downstream.links],
    };
  }

  diagnoseSymptom(symptom: string, scale?: string) {
    const normalizedSymptom = symptom.trim().toLowerCase();
    const normalizedScale = scale?.trim().toLowerCase() || undefined;
    if (!normalizedSymptom) {
      return { symptom: "", scale: normalizedScale ?? "all", interventions: [], playbooks: [] };
    }
    const interventions = this.searchTechniques({ symptom: normalizedSymptom, scale: normalizedScale, sort: "tier", limit: 50 }).items;
    const playbooks = this.db
      .prepare(
        `SELECT p.id, p.name, p.summary, p.metadata
         FROM playbooks p JOIN playbook_symptoms ps ON ps.playbook_id = p.id
         WHERE lower(ps.symptom) = ?`,
      )
      .all(normalizedSymptom) as Array<{ id: string; name: string; summary: string; metadata: string }>;

    return {
      symptom: normalizedSymptom,
      scale: normalizedScale ?? "all",
      interventions,
      playbooks: playbooks.map((p) => JSON.parse(p.metadata) as PlaybookFrontmatter).sort(compareByName),
    };
  }

  listRecipes() {
    const rows = this.db
      .prepare(`SELECT metadata FROM recipes ORDER BY year DESC, name ASC`)
      .all() as Array<{ metadata: string }>;
    return rows.map((r) => JSON.parse(r.metadata) as RecipeFrontmatter).sort(compareRecipes);
  }

  getRecipe(id: string) {
    const row = this.db
      .prepare(`SELECT metadata, body FROM recipes WHERE id = ?`)
      .get(id) as { metadata: string; body: string } | undefined;
    if (!row) return null;
    const meta = JSON.parse(row.metadata) as RecipeFrontmatter;
    const stackCheck = this.checkStack(meta.techniques, undefined, meta.scale_regime);
    return { ...meta, body: row.body, stack_check: stackCheck };
  }

  diffRecipes(aId: string, bId: string) {
    const a = this.getRecipe(aId);
    const b = this.getRecipe(bId);
    if (!a || !b) return null;

    const setA = new Set(a.techniques);
    const setB = new Set(b.techniques);
    const shared = a.techniques.filter((t) => setB.has(t));
    const onlyInA = a.techniques.filter((t) => !setB.has(t));
    const onlyInB = b.techniques.filter((t) => !setA.has(t));

    // Find direct evolution links from A -> B
    const evolutions: Array<{ from: string; to: string }> = [];
    for (const tb of onlyInB) {
      const rows = this.db
        .prepare(`SELECT dst_id FROM edges WHERE src_id = ? AND rel = 'evolved_from'`)
        .all(tb) as Array<{ dst_id: string }>;
      rows.sort((x, y) => compareText(x.dst_id, y.dst_id));
      for (const r of rows) {
        if (onlyInA.includes(r.dst_id)) {
          evolutions.push({ from: r.dst_id, to: tb });
        }
      }
    }

    return {
      recipe_a: { id: a.id, name: a.name, year: a.year, params_total: a.params_total, tokens: a.tokens },
      recipe_b: { id: b.id, name: b.name, year: b.year, params_total: b.params_total, tokens: b.tokens },
      shared,
      only_in_a: onlyInA,
      only_in_b: onlyInB,
      direct_evolutions: evolutions,
    };
  }

  listPlaybooks() {
    const rows = this.db
      .prepare(`SELECT metadata, body FROM playbooks ORDER BY name ASC`)
      .all() as Array<{ metadata: string; body: string }>;
    return rows.map((r) => ({ ...(JSON.parse(r.metadata) as PlaybookFrontmatter), body: r.body })).sort(compareByName);
  }

  getPlaybook(id: string) {
    const row = this.db
      .prepare(`SELECT metadata, body FROM playbooks WHERE id = ?`)
      .get(id) as { metadata: string; body: string } | undefined;
    if (!row) return null;
    return { ...(JSON.parse(row.metadata) as PlaybookFrontmatter), body: row.body };
  }

  listOpenProblems() {
    const rows = this.db
      .prepare(`SELECT metadata, body FROM open_problems ORDER BY name ASC`)
      .all() as Array<{ metadata: string; body: string }>;
    return rows.map((r) => ({ ...(JSON.parse(r.metadata) as OpenProblemFrontmatter), body: r.body })).sort(compareByName);
  }

  listLabs(params?: { q?: string; accelerator?: string; openness?: string }) {
    const rows = this.db
      .prepare(
        `SELECT l.rel_path, l.metadata, l.body,
                (SELECT COUNT(*) FROM lab_docs d WHERE d.lab_id = l.id) as doc_count,
                (SELECT GROUP_CONCAT(d.title || ' ' || d.summary || ' ' || d.body, ' ') FROM lab_docs d WHERE d.lab_id = l.id) as docs_text
         FROM labs l ORDER BY l.name ASC`,
      )
      .all() as Array<{ rel_path: string; metadata: string; body: string; doc_count: number; docs_text: string | null }>;
    const q = params?.q?.trim().toLowerCase();
    const acc = params?.accelerator?.trim().toLowerCase();
    const open = params?.openness?.trim().toLowerCase();

    return rows
      .map((r) => ({
        ...(JSON.parse(r.metadata) as LabFrontmatter),
        rel_path: r.rel_path,
        doc_count: r.doc_count,
        _body: `${r.body}\n${r.docs_text ?? ""}`,
      }))
      .filter((l) => {
        if (open && l.openness.toLowerCase() !== open) return false;
        if (acc) {
          const hwText = [
            ...l.primary_accelerators,
            ...l.interconnects,
            ...l.hardware_fleet.flatMap((h) => [h.cluster_or_fleet, h.accelerators, h.interconnect, ...h.frameworks]),
          ]
            .join(" ")
            .toLowerCase();
          if (!hwText.includes(acc)) return false;
        }
        if (q) {
          const hay = [
            l.id,
            l.name,
            l.region,
            l.summary,
            ...l.primary_accelerators,
            ...l.interconnects,
            ...l.flagship_models,
            ...l.signature_techniques,
            ...l.recipes,
            ...l.hardware_fleet.flatMap((h) => [h.cluster_or_fleet, h.accelerators, h.scale, h.interconnect, ...h.frameworks, ...h.models]),
            l._body,
          ]
            .join(" ")
            .toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      })
      .map(({ _body: _, ...rest }) => rest)
      .sort(compareByName);
  }

  getLab(id: string) {
    const row = this.db
      .prepare(`SELECT rel_path, metadata, body FROM labs WHERE id = ?`)
      .get(id) as { rel_path: string; metadata: string; body: string } | undefined;
    if (!row) return null;
    const docs = this.db
      .prepare(`SELECT rel_path, metadata, body FROM lab_docs WHERE lab_id = ? ORDER BY kind ASC, COALESCE(year, 0) DESC, title ASC`)
      .all(id) as Array<{ rel_path: string; metadata: string; body: string }>;
    return {
      ...(JSON.parse(row.metadata) as LabFrontmatter),
      rel_path: row.rel_path,
      body: row.body,
      documents: docs.map((d) => ({ ...(JSON.parse(d.metadata) as LabDocFrontmatter), rel_path: d.rel_path, body: d.body })).sort(compareLabDocs),
    };
  }

  listSources(q?: string) {
    const mapRow = (row: {
      url: string;
      title: string;
      kind: string;
      host: string;
      technique_count: number;
      tech_ids_csv: string | null;
      recipe_ids_csv: string | null;
      lab_ids_csv: string | null;
    }) => ({
      url: row.url,
      title: row.title,
      kind: row.kind,
      host: row.host,
      technique_count: row.technique_count,
      technique_ids: row.tech_ids_csv ? row.tech_ids_csv.split(",").sort() : [],
      recipe_ids: row.recipe_ids_csv ? row.recipe_ids_csv.split(",").sort() : [],
      lab_ids: row.lab_ids_csv ? row.lab_ids_csv.split(",").sort() : [],
    });

    // Match whole sources so the joins still contribute every linked ID to the aggregates.
    const needle = q?.trim().toLowerCase() ?? "";
    const rows = this.db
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
         WHERE $q = ''
            OR instr(lower(s.title), $q) > 0
            OR instr(lower(s.id), $q) > 0
            OR instr(lower(s.host), $q) > 0
            OR s.id IN (
              SELECT source_id FROM technique_sources WHERE instr(technique_id, $q) > 0
              UNION ALL
              SELECT source_id FROM recipe_sources WHERE instr(recipe_id, $q) > 0
              UNION ALL
              SELECT source_id FROM lab_sources WHERE instr(lab_id, $q) > 0
            )
         GROUP BY s.id ORDER BY technique_count DESC, s.title ASC LIMIT 2000`,
      )
      .all({ $q: needle }) as Parameters<typeof mapRow>[0][];
    return rows.map(mapRow);
  }
}
