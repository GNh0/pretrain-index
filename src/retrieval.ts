import { sliceMarkdownSections } from "./markdown.ts";
import type { CatalogStore, Collection, TechniqueDetail } from "./store.ts";

export function techniqueView(item: TechniqueDetail, options: { compact?: boolean; sections?: string[] }) {
  const detail = options.sections ? { ...item, ...sliceMarkdownSections(item.body, options.sections) } : item;
  if (!options.compact) return detail;
  const edge = ({ rel, id }: { rel: string; id: string }) => ({ rel, id });
  return {
    ...detail,
    observations: detail.observations.map(({ outcome, metric, delta, scale, date, source_label }) =>
      ({ outcome, metric, delta, scale, date, source_label })),
    neighborhood: {
      outgoing: detail.neighborhood.outgoing.map(edge),
      incoming: detail.neighborhood.incoming.map(edge),
    },
    used_in_recipes: detail.used_in_recipes.map(recipe => recipe.id),
  };
}

function slug(value: string) {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
}

function bigrams(value: string) {
  const pairs = new Set<string>();
  for (let i = 1; i < value.length; i++) pairs.add(value.slice(i - 1, i + 1));
  return pairs;
}

// Reward shared slug tokens and partial IDs. Character overlap also handles
// typos in single-word IDs without a quadratic edit-distance matrix.
export function suggestIds(input: string, ids: string[]) {
  const query = slug(input);
  const tokens = new Set(query.split("-"));
  const grams = bigrams(query);
  return ids.map(id => {
    const parts = id.split("-");
    const pairs = bigrams(id);
    const overlap = [...pairs].filter(pair => grams.has(pair)).length;
    const dice = 2 * overlap / Math.max(1, pairs.size + grams.size);
    const shared = parts.filter(part => tokens.has(part)).length;
    const substring = query && (id.includes(query) || query.includes(id)) ? 1 : 0;
    return { id, score: dice + shared / (tokens.size + parts.length) + substring };
  }).sort((a, b) => b.score - a.score || a.id.localeCompare(b.id, "en")).slice(0, 3).map(row => row.id);
}

export function notFound(store: CatalogStore, collection: Collection, id: string) {
  const suggestions = suggestIds(id, store.listIds(collection));
  const hint = suggestions.length ? ` Did you mean: ${suggestions.join(", ")}?` : "";
  return `${collection.slice(0, -1)} "${id}" not found.${hint}`;
}
