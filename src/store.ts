import type {
  LabDocFrontmatter,
  LabFrontmatter,
  OpenProblemFrontmatter,
  PlaybookFrontmatter,
  RecipeFrontmatter,
  Taxonomy,
  TechniqueFrontmatter,
} from "./schema.ts";

export interface TechniqueCard {
  id: string;
  name: string;
  category: string;
  era: number;
  summary: string;
  evidence_tier: string;
  scaling_verdict: string;
  blast_radius: string;
  step_overhead?: string;
  modalities: string[];
  hardware_backends: string[];
  secondary_categories: string[];
  optimizes: string[];
  trades_off: string[];
  scale_regimes: string[];
  symptoms_addressed: string[];
  observation_count: number;
  observation_outcomes?: Partial<Record<TechniqueFrontmatter["observations"][number]["outcome"], number>>;
  edges: TechniqueFrontmatter["edges"];
}

export interface SearchParams {
  backend?: string;
  q?: string;
  category?: string | string[];
  modality?: string;
  scale?: string;
  axis?: string;
  tier?: string;
  verdict?: string;
  blast_radius?: string | string[];
  step_overhead?: string;
  symptom?: string;
  era_min?: number;
  era_max?: number;
  sort?: "relevance" | "newest" | "oldest" | "tier" | "name";
  limit?: number;
  offset?: number;
}

export type TechniqueDetail = TechniqueFrontmatter & {
  rel_path: string;
  body: string;
  neighborhood: { outgoing: Neighbor[]; incoming: Neighbor[] };
  used_in_recipes: Pick<RecipeFrontmatter, "id" | "name" | "year" | "scale_regime">[];
};

type Neighbor = Pick<TechniqueCard, "id" | "name" | "category" | "era" | "evidence_tier"> & { rel: string };

export const budgetModes = ["balanced", "wall-clock", "isoflop"] as const;
export type SetupParams = Pick<SearchParams,
  "scale" | "backend" | "modality" | "axis" | "symptom" | "limit" | "category" | "blast_radius" | "step_overhead"
> & {
  exclude_blast_radius?: string | string[];
  exclude_categories?: string | string[];
  exclude_ids?: string | string[];
  diverse_categories?: boolean;
  budget_mode?: typeof budgetModes[number];
};

export type Collection = "techniques" | "recipes" | "labs" | "playbooks";

export interface CatalogStore {
  readonly taxonomy: Taxonomy;
  listIds(collection: Collection): string[];
  searchTechniques(params: SearchParams): { total: number; items: TechniqueCard[] };
  getTechnique(id: string): TechniqueDetail | null;
  recommendForSetup(params: SetupParams): {
    setup: SetupParams;
    recommendations: TechniqueCard[];
    stack_check: ReturnType<CatalogStore["checkStack"]>;
    skipped_conflicts: Array<{ id: string; conflicts_with: string[] }>;
  };
  checkStack(ids: string[], backend?: string, scale?: string): {
    backend_warnings: Array<{ id: string; required_backends: string[]; requested_backend: string; reason: string }>;
    checked_ids: string[];
    unknown_ids: string[];
    conflicts: Array<{ a: string; b: string; direction: string }>;
    missing_prerequisites: Array<{ technique: string; requires: string; requires_name: string }>;
    active_synergies: Array<{ a: string; b: string }>;
    scale_warnings: Array<{ id: string; verdict: string; evidence_tier: string; requested_scale?: string; reason?: string }>;
  };
  traceLineage(id: string): Record<string, unknown> | null;
  diagnoseSymptom(
    symptom: string,
    scale?: string,
  ): {
    symptom: string;
    scale: string;
    interventions: TechniqueCard[];
    playbooks: PlaybookFrontmatter[];
  };
  listRecipes(): RecipeFrontmatter[];
  getRecipe(id: string): Record<string, unknown> | null;
  diffRecipes(aId: string, bId: string): Record<string, unknown> | null;
  listPlaybooks(): Array<PlaybookFrontmatter & { body: string }>;
  getPlaybook(id: string): (PlaybookFrontmatter & { body: string }) | null;
  listOpenProblems(): Array<OpenProblemFrontmatter & { body: string }>;
  listLabs(params?: { q?: string; accelerator?: string; openness?: string }): Array<LabFrontmatter & { rel_path: string; doc_count: number }>;
  getLab(id: string): (LabFrontmatter & { rel_path: string; body: string; documents: Array<LabDocFrontmatter & { rel_path: string; body: string }> }) | null;
  listSources(q?: string): Array<Record<string, unknown>>;
}

export interface StaticAssetProvider {
  getAgentsMd(): string | null;
  getLlmsTxt(): string | null;
  getManifestJson(): string | null;
  getIndexJsonl(): string | null;
  getGraphJson(): string | null;
  getWebAsset(filename: string): { content: string | Uint8Array; contentType: string } | null;
}

export const compareText = (a: string, b: string) => a.localeCompare(b, "en");
export const compareByName = (a: { name: string; id: string }, b: { name: string; id: string }) =>
  compareText(a.name, b.name) || compareText(a.id, b.id);
export const compareRecipes = (a: { year: number; name: string; id: string }, b: { year: number; name: string; id: string }) =>
  b.year - a.year || compareByName(a, b);
export const compareLabDocs = (
  a: { kind: string; year?: number; title: string; id: string },
  b: { kind: string; year?: number; title: string; id: string },
) => compareText(a.kind, b.kind) || (b.year ?? 0) - (a.year ?? 0) || compareText(a.title, b.title) || compareText(a.id, b.id);
