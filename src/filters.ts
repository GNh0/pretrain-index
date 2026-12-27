import type { Taxonomy } from "./schema.ts";
import { resolveHardwareBackend } from "./search-scoring.ts";
import { budgetModes, type SearchParams, type SetupParams } from "./store.ts";

const taxonomyFields = {
  backend: "hardware_backends", scale: "scale_regimes", modality: "modalities",
  axis: "optimization_axes", symptom: "symptoms", category: "categories",
  tier: "evidence_tiers", verdict: "scaling_verdicts", blast_radius: "blast_radius",
  exclude_blast_radius: "blast_radius", exclude_categories: "categories", step_overhead: "step_overhead",
} as const;

export class FilterError extends Error {}

// A list can combine comma-separated and repeated values.
export function parseList(value: string | string[]) {
  return [value].flat().flatMap(s => s.split(",")).map(s => s.trim());
}

const listFilters = ["category", "exclude_categories", "blast_radius", "exclude_blast_radius", "exclude_ids"] as const;

export type FilterInput = SearchParams & Omit<SetupParams, "budget_mode"> & { budget_mode?: string };

export function normalizeFilters(input: FilterInput, taxonomy: Taxonomy) {
  const { budget_mode, ...rest } = input;
  const applied_filters: SearchParams & SetupParams = { ...rest };
  const resolved: Record<string, string> = {};

  for (const key of listFilters) {
    const value = input[key];
    if (value === undefined) continue;
    const ids = parseList(value);
    if (!ids.length || ids.includes("")) {
      throw new FilterError(`${key} contains an empty ${key === "exclude_ids" ? "technique ID" : "ID"}.`);
    }
    applied_filters[key] = ids.length === 1 ? ids[0] : ids;
  }

  if (budget_mode !== undefined) {
    const value = budget_mode.trim();
    const lower = value.toLowerCase();
    const mode = /^(?:fixed[-_ ]?)?wall[-_ ]?clock$/.test(lower)
      ? "wall-clock" : budgetModes.find(id => id === lower);
    if (!mode) throw new FilterError(`Unknown budget_mode "${value}". Choose one of ${budgetModes.join(", ")}.`);
    applied_filters.budget_mode = mode;
    if (mode !== lower) resolved.budget_mode = `${value} -> ${mode}`;
  }

  function canonical(key: keyof typeof taxonomyFields, raw: string) {
    const value = raw.trim();
    const lower = value.toLowerCase();
    const choices = taxonomy[taxonomyFields[key]] ?? [];
    const alias = key === "backend" ? resolveHardwareBackend(value)?.id
      : key === "scale" && lower === "tiny" ? "tiny-speedrun" : undefined;
    const match = choices.find(choice => choice.id.toLowerCase() === (alias ?? lower));
    if (match) {
      if (alias && alias !== lower) resolved[key] = `${value} -> ${match.id}`;
      return match.id;
    }
    const allowed = choices.map(choice => key === "scale" && choice.label
      ? `${choice.id} (${choice.label.replace(/\s/g, "")})` : choice.id).join(", ");
    throw new FilterError(`Unknown ${key} "${value}". Choose one of ${allowed}.`);
  }

  for (const key of Object.keys(taxonomyFields) as (keyof typeof taxonomyFields)[]) {
    const value = applied_filters[key];
    if (value === undefined) continue;
    const normalized = Array.isArray(value) ? value.map(id => canonical(key, id)) : canonical(key, value);
    Object.assign(applied_filters, { [key]: normalized });
  }
  return { applied_filters, ...(Object.keys(resolved).length > 0 && { resolved_aliases: resolved }) };
}
