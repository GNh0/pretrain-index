import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import YAML from "yaml";
import { z } from "zod";

export const ROOT_DIR = resolve(import.meta.dirname, "..");

export interface TaxonomyItem {
  id: string;
  name?: string;
  label?: string;
  short?: string;
  pillar?: string;
  inverse?: string;
  description?: string;
}

export interface Taxonomy {
  version: string;
  pillars: TaxonomyItem[];
  categories: TaxonomyItem[];
  modalities: TaxonomyItem[];
  hardware_backends: TaxonomyItem[];
  optimization_axes: TaxonomyItem[];
  scale_regimes: TaxonomyItem[];
  scaling_verdicts: TaxonomyItem[];
  evidence_tiers: TaxonomyItem[];
  blast_radius: TaxonomyItem[];
  step_overhead?: TaxonomyItem[];
  edge_relations: TaxonomyItem[];
  symptoms: TaxonomyItem[];
}

let cachedTaxonomy: Taxonomy | null = null;

export function loadTaxonomy(): Taxonomy {
  if (!cachedTaxonomy) {
    const raw = readFileSync(resolve(ROOT_DIR, "taxonomy.yaml"), "utf8");
    cachedTaxonomy = YAML.parse(raw) as Taxonomy;
  }
  return cachedTaxonomy;
}

const kebabId = z
  .string()
  .min(2)
  .max(80)
  .regex(/^[a-z0-9]+(?:-[a-z0-9]+)*$/, "must be lowercase kebab-case");

const httpUrl = z
  .string()
  .url("must be a valid URL")
  .refine((u) => u.startsWith("http://") || u.startsWith("https://"), "must use http(s)");

function enumFrom(items: TaxonomyItem[], fieldName: string) {
  const valid = new Set(items.map((i) => i.id));
  return z.string().refine((val) => valid.has(val), {
    message: `invalid ${fieldName}; allowed: ${[...valid].join(", ")}`,
  });
}

export function createSchemas(tax: Taxonomy = loadTaxonomy()) {
  const categoryEnum = enumFrom(tax.categories, "category");
  const modalityEnum = enumFrom(tax.modalities, "modality");
  const axisEnum = enumFrom(tax.optimization_axes, "optimization_axis");
  const scaleRegimeEnum = enumFrom(tax.scale_regimes, "scale_regime");
  const scalingVerdictEnum = enumFrom(tax.scaling_verdicts, "scaling_verdict");
  const evidenceTierEnum = enumFrom(tax.evidence_tiers, "evidence_tier");
  const blastRadiusEnum = enumFrom(tax.blast_radius, "blast_radius");
  const symptomEnum = enumFrom(tax.symptoms, "symptom");

  const SourceSchema = z.object({
    title: z.string().min(2),
    url: httpUrl,
    archive_url: httpUrl.optional(),
    kind: z
      .enum(["paper", "repository", "pull_request", "issue", "blog", "report", "talk", "post", "docs"])
      .default("paper"),
  });

  const ObservationSchema = z.object({
    source_label: z.string().min(2),
    date: z
      .string()
      .regex(/^\d{4}(-\d{2}(-\d{2})?)?$/, "must be YYYY, YYYY-MM, or YYYY-MM-DD")
      .optional(),
    scale: z
      .object({
        params_total: z.string().optional(),
        params_active: z.string().optional(),
        tokens: z.string().optional(),
        seq_len: z.union([z.number().int().positive(), z.string()]).optional(),
        batch_tokens: z.string().optional(),
        precision: z.string().optional(),
        hardware: z.string().optional(),
      })
      .optional(),
    outcome: z.enum(["positive", "neutral", "negative", "mixed"]),
    metric: z.string().min(1),
    delta: z.string().min(1),
    notes: z.string().optional(),
    source_url: httpUrl,
    locator: z.string().min(1, "must cite a specific table, section, PR, or run log"),
  });

  const EdgesSchema = z
    .object({
      requires: z.array(kebabId).default([]),
      synergizes_with: z.array(kebabId).default([]),
      conflicts_with: z.array(kebabId).default([]),
      evolved_from: z.array(kebabId).default([]),
    })
    .default({
      requires: [],
      synergizes_with: [],
      conflicts_with: [],
      evolved_from: [],
    });

  const AssumptionsSchema = z
    .object({
      relies_on: z.array(z.string()).default([]),
      why_it_stalled: z.string().default(""),
    })
    .optional();

  const TechniqueFrontmatterSchema = z.object({
    // 8 required core fields
    id: kebabId,
    name: z.string().min(2).max(160),
    category: categoryEnum,
    modalities: z.array(modalityEnum).min(1),
    era: z.number().int().min(1950).max(2035),
    summary: z.string().min(15).max(500),
    optimizes: z.array(axisEnum).min(1),
    evidence_tier: evidenceTierEnum,

    // Optional rich fields
    status: z.enum(["active", "superseded", "historical", "contested"]).default("active"),
    aliases: z.array(z.string()).default([]),
    hardware_backends: z.array(enumFrom(tax.hardware_backends, "hardware_backend")).min(1).default(["hardware-agnostic"]),
    secondary_categories: z.array(categoryEnum).default([]),
    scale_regimes: z.array(scaleRegimeEnum).default([]),
    scaling_verdict: scalingVerdictEnum.default("untested-at-scale"),
    trades_off: z.array(axisEnum).default([]),
    blast_radius: blastRadiusEnum.optional(),
    step_overhead: enumFrom(tax.step_overhead ?? [], "step_overhead").optional(),
    symptoms_addressed: z.array(symptomEnum).default([]),
    edges: EdgesSchema,
    observations: z.array(ObservationSchema).default([]),
    assumptions: AssumptionsSchema,
    sources: z.array(SourceSchema).default([]),
  });

  const RecipeFrontmatterSchema = z.object({
    id: kebabId,
    name: z.string().min(2).max(160),
    year: z.number().int().min(1980).max(2035),
    scale_regime: scaleRegimeEnum,
    modalities: z.array(modalityEnum).min(1),
    params_total: z.string().min(1),
    params_active: z.string().optional(),
    tokens: z.string().min(1),
    summary: z.string().min(15).max(500),
    techniques: z.array(kebabId).min(1),
    sources: z.array(SourceSchema).default([]),
  });

  const PlaybookFrontmatterSchema = z.object({
    id: kebabId,
    name: z.string().min(2).max(160),
    target_scale_regimes: z.array(scaleRegimeEnum).min(1),
    symptoms: z.array(symptomEnum).default([]),
    summary: z.string().min(15).max(500),
    techniques: z.array(kebabId).default([]),
  });

  const OpenProblemFrontmatterSchema = z.object({
    id: kebabId,
    name: z.string().min(2).max(160),
    status: z.enum(["open", "partially-solved", "active-frontier"]).default("open"),
    modalities: z.array(modalityEnum).min(1),
    scale_regimes: z.array(scaleRegimeEnum).default([]),
    related_techniques: z.array(kebabId).default([]),
    summary: z.string().min(15).max(500),
  });

  const LabHardwareClusterSchema = z.object({
    cluster_or_fleet: z.string().min(2),
    accelerators: z.string().min(2),
    scale: z.string().min(2),
    interconnect: z.string().min(2),
    frameworks: z.array(z.string()).default([]),
    models: z.array(z.string()).default([]),
    evidence_tier: evidenceTierEnum.default("T3_production_adopted"),
  });

  const LabFrontmatterSchema = z.object({
    id: kebabId,
    name: z.string().min(2).max(160),
    region: z.string().min(2).max(80),
    openness: z.enum(["open-weights-and-data", "open-weights", "hybrid", "closed-frontier"]),
    last_verified: z
      .string()
      .regex(/^\d{4}-\d{2}-\d{2}$/, "must be YYYY-MM-DD")
      .optional(),
    primary_accelerators: z.array(z.string()).min(1),
    interconnects: z.array(z.string()).default([]),
    flagship_models: z.array(z.string()).min(1),
    summary: z.string().min(15).max(500),
    hardware_fleet: z.array(LabHardwareClusterSchema).min(1),
    signature_techniques: z.array(kebabId).min(1),
    recipes: z.array(kebabId).default([]),
    sources: z.array(SourceSchema).min(1),
  });

  const LabDocFrontmatterSchema = z.object({
    id: kebabId,
    lab: kebabId,
    kind: z.enum(["model", "hardware", "ops", "data", "note"]),
    title: z.string().min(2).max(160),
    year: z.number().int().min(1980).max(2035).optional(),
    last_verified: z
      .string()
      .regex(/^\d{4}-\d{2}-\d{2}$/, "must be YYYY-MM-DD")
      .optional(),
    summary: z.string().min(15).max(500),
    techniques: z.array(kebabId).default([]),
    sources: z.array(SourceSchema).default([]),
  });

  return {
    TechniqueFrontmatterSchema,
    RecipeFrontmatterSchema,
    PlaybookFrontmatterSchema,
    OpenProblemFrontmatterSchema,
    LabFrontmatterSchema,
    LabDocFrontmatterSchema,
    LabHardwareClusterSchema,
    SourceSchema,
    ObservationSchema,
  };
}

export type TechniqueFrontmatter = z.infer<ReturnType<typeof createSchemas>["TechniqueFrontmatterSchema"]>;
export type RecipeFrontmatter = z.infer<ReturnType<typeof createSchemas>["RecipeFrontmatterSchema"]>;
export type PlaybookFrontmatter = z.infer<ReturnType<typeof createSchemas>["PlaybookFrontmatterSchema"]>;
export type OpenProblemFrontmatter = z.infer<ReturnType<typeof createSchemas>["OpenProblemFrontmatterSchema"]>;
export type LabFrontmatter = z.infer<ReturnType<typeof createSchemas>["LabFrontmatterSchema"]>;
export type LabDocFrontmatter = z.infer<ReturnType<typeof createSchemas>["LabDocFrontmatterSchema"]>;
