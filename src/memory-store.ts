import { TechniqueIndex, toCard } from "./search-scoring.ts";
import type {
  LabDocFrontmatter,
  LabFrontmatter,
  OpenProblemFrontmatter,
  PlaybookFrontmatter,
  RecipeFrontmatter,
  Taxonomy,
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
  type StaticAssetProvider,
} from "./store.ts";

export interface WorkerBundle {
  techniques: Array<{
    rel_path: string;
    meta: TechniqueFrontmatter;
    body: string;
  }>;
  edges: Array<{ src: string; rel: "requires" | "synergizes_with" | "conflicts_with" | "evolved_from"; dst: string }>;
  recipes: Array<{ meta: RecipeFrontmatter; body: string }>;
  playbooks: Array<{ meta: PlaybookFrontmatter; body: string }>;
  openProblems: Array<{ meta: OpenProblemFrontmatter; body: string }>;
  labs: Array<{ rel_path: string; meta: LabFrontmatter; body: string }>;
  labDocs?: Array<{ rel_path: string; meta: LabDocFrontmatter; body: string }>;
  sources: Array<{
    url: string;
    title: string;
    kind: string;
    host: string;
    technique_count: number;
    technique_ids: string[];
    recipe_ids: string[];
    lab_ids: string[];
  }>;
  staticAssets: {
    agentsMd: string;
    llmsTxt: string;
    manifestJson: string;
    indexJsonl: string;
    graphJson: string;
    web: Record<string, { content: string; contentType: string }>;
  };
}

export class MemoryCatalogStore implements CatalogStore {
  readonly taxonomy: Taxonomy;
  private techniques: TechniqueIndex;
  private techMap: Map<string, WorkerBundle["techniques"][number]>;
  private edgesBySrc: Map<string, Array<{ rel: string; dst: string }>>;
  private edgesByDst: Map<string, Array<{ rel: string; src: string }>>;
  private recipes: Array<{ meta: RecipeFrontmatter; body: string }>;
  private recipeMap: Map<string, { meta: RecipeFrontmatter; body: string }>;
  private recipesByTech: Map<string, Array<{ id: string; name: string; year: number; scale_regime: string }>>;
  private playbooks: Array<{ meta: PlaybookFrontmatter; body: string }>;
  private playbookMap: Map<string, { meta: PlaybookFrontmatter; body: string }>;
  private openProblems: Array<{ meta: OpenProblemFrontmatter; body: string }>;
  private labs: Array<{ rel_path: string; meta: LabFrontmatter; body: string }>;
  private labMap: Map<string, { rel_path: string; meta: LabFrontmatter; body: string }>;
  private labDocsByLab: Map<string, Array<{ rel_path: string; meta: LabDocFrontmatter; body: string }>>;
  private sources: WorkerBundle["sources"];

  constructor(bundle: WorkerBundle) {
    this.taxonomy = JSON.parse(bundle.staticAssets.manifestJson).taxonomy;
    this.techMap = new Map(bundle.techniques.map(t => [t.meta.id, t]));
    this.techniques = new TechniqueIndex(bundle.techniques.map(t => toCard(t.meta)), id => {
      const t = this.techMap.get(id)!;
      return { aliases: t.meta.aliases, body: t.body };
    });

    this.edgesBySrc = new Map();
    this.edgesByDst = new Map();
    for (const e of bundle.edges) {
      const sList = this.edgesBySrc.get(e.src) ?? [];
      sList.push({ rel: e.rel, dst: e.dst });
      this.edgesBySrc.set(e.src, sList);

      const dList = this.edgesByDst.get(e.dst) ?? [];
      dList.push({ rel: e.rel, src: e.src });
      this.edgesByDst.set(e.dst, dList);
    }

    this.recipes = [...bundle.recipes].sort((a, b) => compareRecipes(a.meta, b.meta));
    this.recipeMap = new Map(this.recipes.map((r) => [r.meta.id, r]));
    this.recipesByTech = new Map();
    for (const r of this.recipes) {
      for (const tid of r.meta.techniques) {
        const list = this.recipesByTech.get(tid) ?? [];
        list.push({
          id: r.meta.id,
          name: r.meta.name,
          year: r.meta.year,
          scale_regime: r.meta.scale_regime,
        });
        this.recipesByTech.set(tid, list);
      }
    }

    this.playbooks = [...bundle.playbooks].sort((a, b) => compareByName(a.meta, b.meta));
    this.playbookMap = new Map(this.playbooks.map((p) => [p.meta.id, p]));
    this.openProblems = [...bundle.openProblems].sort((a, b) => compareByName(a.meta, b.meta));
    this.labs = [...(bundle.labs ?? [])].sort((a, b) => compareByName(a.meta, b.meta));
    this.labMap = new Map(this.labs.map((l) => [l.meta.id, l]));
    this.labDocsByLab = new Map();
    for (const d of bundle.labDocs ?? []) {
      const list = this.labDocsByLab.get(d.meta.lab) ?? [];
      list.push(d);
      this.labDocsByLab.set(d.meta.lab, list);
    }
    for (const list of this.labDocsByLab.values()) {
      list.sort((a, b) => compareLabDocs(a.meta, b.meta));
    }
    this.sources = bundle.sources;
  }

  listIds(collection: Collection) {
    const maps = { techniques: this.techMap, recipes: this.recipeMap, labs: this.labMap, playbooks: this.playbookMap };
    return [...maps[collection].keys()];
  }

  searchTechniques(params: SearchParams) {
    return this.techniques.searchTechniques(params);
  }

  recommendForSetup(params: SetupParams) {
    return this.techniques.recommendForSetup(params);
  }

  getTechnique(id: string) {
    const t = this.techMap.get(id);
    if (!t) return null;

    const outgoing = (this.edgesBySrc.get(id) ?? [])
      .map((e) => {
        const dst = this.techMap.get(e.dst);
        if (!dst) return null;
        return {
          rel: e.rel,
          id: dst.meta.id,
          name: dst.meta.name,
          category: dst.meta.category,
          era: dst.meta.era,
          evidence_tier: dst.meta.evidence_tier,
        };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null)
      .sort((a, b) => compareText(a.rel, b.rel) || compareText(a.id, b.id));

    const incoming = (this.edgesByDst.get(id) ?? [])
      .map((e) => {
        const src = this.techMap.get(e.src);
        if (!src) return null;
        return {
          rel: e.rel,
          id: src.meta.id,
          name: src.meta.name,
          category: src.meta.category,
          era: src.meta.era,
          evidence_tier: src.meta.evidence_tier,
        };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null)
      .sort((a, b) => compareText(a.rel, b.rel) || compareText(a.id, b.id));

    return {
      ...t.meta,
      rel_path: t.rel_path,
      body: t.body,
      neighborhood: { outgoing, incoming },
      used_in_recipes: this.recipesByTech.get(id) ?? [],
    };
  }

  checkStack(ids: string[], backend?: string, scale?: string) {
    return this.techniques.checkStack(ids, backend, scale);
  }

  traceLineage(id: string) {
    const rootItem = this.techMap.get(id);
    if (!rootItem) return null;

    const walk = (direction: "upstream" | "downstream") => {
      const visited = new Set<string>([id]);
      const nodes: Array<{ id: string; name: string; category: string; era: number; depth: number }> = [];
      const links: Array<{ src: string; dst: string; rel: "evolved_from" }> = [];
      const queue: Array<{ cur: string; depth: number }> = [{ cur: id, depth: 0 }];

      while (queue.length > 0) {
        const { cur, depth } = queue.shift()!;
        if (depth >= 8) continue;

        const nextIds = (
          direction === "upstream"
            ? (this.edgesBySrc.get(cur) ?? []).filter((e) => e.rel === "evolved_from").map((e) => e.dst)
            : (this.edgesByDst.get(cur) ?? []).filter((e) => e.rel === "evolved_from").map((e) => e.src)
        ).sort(compareText);

        for (const nextId of nextIds) {
          const next = this.techMap.get(nextId);
          if (!next) continue;
          links.push(
            direction === "upstream"
              ? { src: cur, dst: nextId, rel: "evolved_from" }
              : { src: nextId, dst: cur, rel: "evolved_from" },
          );
          if (!visited.has(nextId)) {
            visited.add(nextId);
            nodes.push({
              id: next.meta.id,
              name: next.meta.name,
              category: next.meta.category,
              era: next.meta.era,
              depth: depth + 1,
            });
            queue.push({ cur: nextId, depth: depth + 1 });
          }
        }
      }
      return { nodes, links };
    };

    const upstream = walk("upstream");
    const downstream = walk("downstream");

    return {
      root: {
        id: rootItem.meta.id,
        name: rootItem.meta.name,
        category: rootItem.meta.category,
        era: rootItem.meta.era,
        evidence_tier: rootItem.meta.evidence_tier,
      },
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
    const playbooks = this.playbooks.filter((p) => p.meta.symptoms.some((s) => s.toLowerCase() === normalizedSymptom)).map((p) => p.meta);
    return { symptom: normalizedSymptom, scale: normalizedScale ?? "all", interventions, playbooks };
  }

  listRecipes(): RecipeFrontmatter[] {
    return this.recipes.map((r) => r.meta);
  }

  getRecipe(id: string) {
    const r = this.recipeMap.get(id);
    if (!r) return null;
    return {
      ...r.meta,
      body: r.body,
      stack_check: this.checkStack(r.meta.techniques, undefined, r.meta.scale_regime),
    };
  }

  diffRecipes(aId: string, bId: string) {
    const a = this.recipeMap.get(aId)?.meta;
    const b = this.recipeMap.get(bId)?.meta;
    if (!a || !b) return null;

    const setA = new Set(a.techniques);
    const setB = new Set(b.techniques);
    const shared = a.techniques.filter((t) => setB.has(t));
    const onlyInA = a.techniques.filter((t) => !setB.has(t));
    const onlyInB = b.techniques.filter((t) => !setA.has(t));

    const evolutions: Array<{ from: string; to: string }> = [];
    for (const tb of onlyInB) {
      const parents = (this.edgesBySrc.get(tb) ?? [])
        .filter((e) => e.rel === "evolved_from" && onlyInA.includes(e.dst))
        .map((e) => e.dst)
        .sort(compareText);
      for (const from of parents) {
        evolutions.push({ from, to: tb });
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
    return this.playbooks.map((p) => ({ ...p.meta, body: p.body }));
  }

  getPlaybook(id: string) {
    const p = this.playbookMap.get(id);
    if (!p) return null;
    return { ...p.meta, body: p.body };
  }

  listOpenProblems() {
    return this.openProblems.map((op) => ({ ...op.meta, body: op.body }));
  }

  listLabs(params?: { q?: string; accelerator?: string; openness?: string }) {
    const q = params?.q?.trim().toLowerCase();
    const acc = params?.accelerator?.trim().toLowerCase();
    const open = params?.openness?.trim().toLowerCase();
    return this.labs
      .filter((entry) => {
        const l = entry.meta;
        const docs = this.labDocsByLab.get(l.id) ?? [];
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
            entry.body,
            ...docs.flatMap((d) => [d.meta.title, d.meta.summary, d.body]),
          ]
            .join(" ")
            .toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      })
      .map((entry) => ({
        ...entry.meta,
        rel_path: entry.rel_path,
        doc_count: (this.labDocsByLab.get(entry.meta.id) ?? []).length,
      }));
  }

  getLab(id: string) {
    const l = this.labMap.get(id);
    if (!l) return null;
    const docs = this.labDocsByLab.get(id) ?? [];
    return {
      ...l.meta,
      rel_path: l.rel_path,
      body: l.body,
      documents: docs.map((d) => ({ ...d.meta, rel_path: d.rel_path, body: d.body })),
    };
  }

  listSources(q?: string) {
    if (q && q.trim()) {
      const needle = q.trim().toLowerCase();
      return this.sources
        .filter(
          (s) =>
            s.title.toLowerCase().includes(needle) ||
            s.url.toLowerCase().includes(needle) ||
            s.host.toLowerCase().includes(needle) ||
            s.technique_ids.some((id) => id.toLowerCase().includes(needle)) ||
            s.recipe_ids.some((id) => id.toLowerCase().includes(needle)) ||
            (s.lab_ids || []).some((id) => id.toLowerCase().includes(needle)),
        )
        .slice(0, 2000);
    }
    return this.sources.slice(0, 2000);
  }
}

export function createBundleAssetProvider(bundle: WorkerBundle): StaticAssetProvider {
  return {
    getAgentsMd: () => bundle.staticAssets.agentsMd,
    getLlmsTxt: () => bundle.staticAssets.llmsTxt,
    getManifestJson: () => bundle.staticAssets.manifestJson,
    getIndexJsonl: () => bundle.staticAssets.indexJsonl,
    getGraphJson: () => bundle.staticAssets.graphJson,
    getWebAsset(filename: string) {
      // Avoid duplicating every body in the Worker bundle.
      if (filename === "search-text.json") {
        const entries = bundle.techniques.map(({ meta, body }) => [meta.id, { aliases: meta.aliases, body }]);
        return { content: JSON.stringify(Object.fromEntries(entries)), contentType: "application/json" };
      }
      return bundle.staticAssets.web[filename] ?? null;
    },
  };
}
