import type { Taxonomy } from "./schema.ts";
import { resolveHardwareBackend } from "./search-scoring.ts";
import type { SearchParams, SetupParams } from "./store.ts";

const taxonomyFields = {
  backend: "hardware_backends", scale: "scale_regimes", modality: "modalities",
  axis: "optimization_axes", symptom: "symptoms", category: "categories",
  tier: "evidence_tiers", verdict: "scaling_verdicts", blast_radius: "blast_radius",
  exclude_blast_radius: "blast_radius", exclude_categories: "categories", step_overhead: "step_overhead",
} as const;

export class FilterError extends Error {}

// HTTP query parameters and CLI flags accept comma-separated lists or repeated values.
export function parseList(value: string | string[]) {
  return [value].flat().flatMap(s => s.split(",")).map(s => s.trim());
}

export function parseSelection(value: string | string[]) {
  const ids = parseList(value);
  return ids.length === 1 ? ids[0] : ids;
}

export function normalizeFilters(input: SearchParams & SetupParams, taxonomy: Taxonomy) {
  const applied_filters = { ...input };
  const resolved: Record<string, string> = {};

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
    const value = input[key];
    if (value === undefined) continue;
    const normalized = Array.isArray(value) ? value.map(id => canonical(key, id)) : canonical(key, value);
    Object.assign(applied_filters, { [key]: normalized });
  }
  return { applied_filters, ...(Object.keys(resolved).length > 0 && { resolved_aliases: resolved }) };
}
