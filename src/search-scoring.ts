// This module also ships as a standalone browser module. Keep imports type-only.
import type { TechniqueFrontmatter } from "./schema.ts";
import type { CatalogStore, SearchParams, SetupParams, TechniqueCard } from "./store.ts";

const aliasGroups = [
  ["mla", "multi head latent attention", "multihead latent attention"],
  ["gqa", "grouped query attention"],
  ["mqa", "multi query attention"],
  ["qk norm", "qknorm", "query key normalization"],
  ["mhc", "manifold constrained hyper connections"],
  ["wsd", "warmup stable decay"],
  ["mtp", "multi token prediction"],
  ["fp4", "nvfp4", "mxfp4"],
  ["fp8", "mxfp8", "blockwise"],
  ["language model", "language models", "llm", "llms"],
  ["byte level", "raw bytes", "byte latent", "byte based"],
  ["bpb", "bits per byte"],
  ["moe", "mixture of experts", "router"],
  ["mlx", "apple mlx", "apple silicon"],
  ["fa2", "fa3", "fa4", "flashattention", "flash attention", "flashattention 2", "flashattention 3", "flashattention 4"],
  ["swa", "ema", "exponential moving average", "checkpoint averaging", "weight averaging"],
  ["ademamix", "dual ema", "slow momentum"],
  ["d2z", "linear decay", "straight to zero", "decay to zero"],
  ["untied", "untie", "weight tying", "tied embeddings", "output head"],
  ["muon", "normuon", "newton schulz", "meqmuon"],
  ["mup", "μp", "maximal update parametrization", "completep"],
  ["rope", "rotary", "rotary position", "rotary embedding", "yarn"],
  ["swiglu", "geglu", "glu"],
  ["z loss", "zloss", "router z loss", "logit"],
  ["fsdp", "zero", "fully sharded"],
  ["pp", "pipeline parallelism", "dualpipe", "zero bubble"],
  ["ep", "expert parallelism", "deepep"],
  ["vla", "vision language action", "robotics"],
  ["jepa", "joint embedding predictive"],
  ["ssm", "state space", "mamba", "deltanet"],
  ["qat", "quantization aware", "bitnet"],
  ["spike", "loss spike", "divergence", "grad norm"],
  ["oom", "activation checkpointing", "memory"],
  ["tpu", "pallas", "xla", "ironwood"],
  ["h100", "b200", "gb200", "hopper", "blackwell", "cuda hopper blackwell"],
  ["rmsnorm", "rms norm", "root mean square normalization"],
  ["adamw", "decoupled weight decay"],
  ["tp", "tensor parallelism"],
];
// Treat scale phrases as relevance hints. Only an explicit filter excludes other regimes.
const scaleHints = new Map([
  ["small scale", "tiny-speedrun"], ["tiny scale", "tiny-speedrun"],
  ["large scale", "large"], ["frontier scale", "frontier"],
]);
const genericTerms = new Set([
  "model", "language model", "pretraining", "training", "efficiency", "method",
  "how", "to", "train", "a", "the", "for", "with", "in", "of", "on",
  "optimizer", "schedule", "short", "fast", "slow", "convergence", "budget", "small", "tiny",
  "large", "scale", "parameter", "param", "second", "minute", "transformer", "network", "neural",
  "better", "improve", "best", "using", "use", "setup", "recipe", "stack", "run", "runs",
]);

// Normalize the same vocabulary in queries, alias phrases and indexed fields.
// Avoid broad -ed/-ing stripping (e.g. gated, training) and short acronym stems.
const inflections = new Map([
  ["untied", "untie"], ["untying", "untie"], ["clipped", "clip"], ["clipping", "clip"],
  ["fused", "fuse"], ["quantized", "quantize"], ["averaged", "average"], ["averaging", "average"],
]);
function normalize(text: string) {
  return tokenize(text).replace(/\b[a-z]{5,}\b/g, word => inflections.get(word)
    ?? (word.endsWith("s") && !/(ss|is|us|as)$/.test(word) ? word.slice(0, -1) : word));
}

const aliases = new Map(aliasGroups.flatMap(group => {
  const terms = [...new Set(group.map(normalize))];
  return terms.map(term => [term, terms] as const);
}));
const longest = Math.max(...Array.from(aliases.keys(), term => term.split(" ").length));

function tokenize(text: string) {
  return text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
}

// Greedy phrase matching keeps "apple silicon" one concept even inside a longer query.
// Preserve hyphenated slugs and decimals as phrases to avoid broad accidental hits.
function concepts(query: string) {
  const parts = (query.toLowerCase().match(/[\p{L}\p{N}]+(?:[-.][\p{L}\p{N}]+)*/gu) ?? []).map(normalize);
  const result = new Set<string>();
  for (let i = 0; i < parts.length;) {
    let end = Math.min(parts.length, i + longest);
    while (end > i + 1) {
      const phrase = parts.slice(i, end).join(" ");
      // Keep quantities bound to their units, e.g. parameter counts vs hours of audio.
      if (aliases.has(phrase) || scaleHints.has(phrase) || /^\d+[kmbt]? (parameter|param|second|minute|hour|token)$/.test(phrase)) break;
      end--;
    }
    result.add(parts.slice(i, end).join(" "));
    i = end;
  }
  return [...result].map(term => [term, ...(aliases.get(term) ?? []).filter(a => a !== term)]);
}

const backendNames = {
  "cuda-ampere-ada": ["l4", "t4", "a10", "a10g", "a40", "a100", "3090", "rtx3090", "rtx 3090",
    "4090", "rtx4090", "rtx 4090", "ada", "ampere", "cuda-ada", "cuda-ampere", "cuda"],
  "cuda-hopper-blackwell": ["h100", "h200", "h800", "b100", "b200", "b300", "gb200", "gb300",
    "hopper", "blackwell", "cuda-hopper", "cuda-blackwell"],
  "cuda-multi-node": ["infiniband", "rocev2", "nvl72", "multi-node", "multinode", "cluster"],
  "apple-mlx": ["m1", "m2", "m3", "m4", "apple-silicon", "apple silicon", "mlx", "metal"],
  tpu: ["tpu-v4", "tpu-v5", "tpu-v5p", "tpu-v6e", "v5p", "v6e", "ironwood", "xla", "pallas"],
  "amd-rocm": ["mi250x", "mi300x", "mi355x", "rocm", "amd"],
  "aws-trainium": ["trn1", "trn2", "trn3", "trainium", "neuron"],
  "hardware-agnostic": ["cpu", "portable", "agnostic", "any"],
};
const backendIds = new Map(Object.entries(backendNames).flatMap(([id, names]) =>
  [id, ...names].map(name => [name, id] as const)));

export function resolveHardwareBackend(raw?: string): { id: string; resolvedFrom?: string } | null {
  const name = raw?.trim();
  if (!name) return null;
  const key = name.toLowerCase();
  const id = backendIds.get(key);
  return id ? { id, ...(key !== id && { resolvedFrom: name }) } : null;
}

export function supportsBackend(tags: string[], backend?: string) {
  if (!backend) return true;
  const requested = resolveHardwareBackend(backend)?.id;
  if (!requested) return false;
  return tags.includes("hardware-agnostic") || tags.includes(requested)
    || (requested === "cuda-multi-node" && tags.includes("cuda-hopper-blackwell"))
    || (["cuda-hopper-blackwell", "cuda-multi-node"].includes(requested) && tags.includes("cuda-ampere-ada"));
}

export function toCard(m: TechniqueFrontmatter): TechniqueCard {
  const outcomes: NonNullable<TechniqueCard["observation_outcomes"]> = {};
  for (const { outcome } of m.observations) {
    outcomes[outcome] = (outcomes[outcome] ?? 0) + 1;
  }
  return {
    id: m.id, name: m.name, category: m.category, era: m.era, summary: m.summary,
    evidence_tier: m.evidence_tier, scaling_verdict: m.scaling_verdict,
    blast_radius: m.blast_radius ?? "unspecified", modalities: m.modalities,
    ...(m.step_overhead && { step_overhead: m.step_overhead }),
    secondary_categories: m.secondary_categories, hardware_backends: m.hardware_backends,
    optimizes: m.optimizes, trades_off: m.trades_off, scale_regimes: m.scale_regimes,
    symptoms_addressed: m.symptoms_addressed, observation_count: m.observations.length, edges: m.edges,
    ...(m.observations.length > 0 && { observation_outcomes: outcomes }),
  };
}

type Extra = { aliases: string[]; body: string };

function fields(t: TechniqueCard, extra: Extra) {
  const names = extra.aliases;
  const tags = [t.category, ...t.secondary_categories, ...names, ...t.modalities, ...t.optimizes,
    ...t.scale_regimes, ...t.symptoms_addressed, t.evidence_tier, t.scaling_verdict];
  const text = [t.id, t.name, t.summary, tags.join(" "), extra.body, t.hardware_backends.join(" ")]
    .map(value => " " + normalize(value) + " ");
  return { text, names: names.map(normalize) };
}

const weights = [40, 16, 7, 3, 1, 1];
function conceptScore(text: string[], terms: string[]) {
  let best = 0;
  for (const term of terms) {
    let score = 0;
    const direct = term === terms[0];
    // Broad related words should only expand into titles/IDs, not incidental prose.
    const count = !direct && ["logit", "zero", "memory", "blockwise"].includes(term) ? 2 : text.length;
    for (let i = 0; i < count; i++) {
      const field = text[i];
      const needle = " " + term + " ";
      const first = field.indexOf(needle);
      if (first >= 0) {
        let tf = 1;
        for (let pos = first; (pos = field.indexOf(needle, pos + needle.length - 1)) >= 0;) tf++;
        // Saturating term frequency prevents repeated body mentions dominating titles.
        score += weights[i] * (2 * tf / (1 + tf));
      } else if (term === "mlx") {
        // mlx5 is a network device, unrelated to Apple MLX.
        continue;
      } else if (term.length >= 3 && field.includes(" " + term)) {
        score += weights[i] * 0.8;
      } else if ((term.length >= 4 || term === "fp4" || term === "fp8") && !term.includes(" ") && field.includes(term)) {
        score += weights[i] * 0.55;
      }
    }
    if (direct && text[0].startsWith(" " + term + " ")) score += 15;
    best = Math.max(best, score * (direct ? 1 : 0.7));
  }
  return best;
}

function selections(value?: string | string[]) {
  return (Array.isArray(value) ? value : value ? [value] : []).map(id => id.toLowerCase());
}

function tier(t: TechniqueCard) { return Number(t.evidence_tier[1]); }
function scales(t: TechniqueCard) { return Number(t.scaling_verdict === "scales-up"); }
function scaleMismatch(t: TechniqueCard, scale?: string) {
  if (!scale) return;
  if (((scale === "large" || scale === "frontier") && t.scaling_verdict === "small-scale-only")
    || (scale === "tiny-speedrun" && t.scaling_verdict === "large-scale-only")) {
    return `The ${t.scaling_verdict} verdict conflicts with the requested scale ${scale}.`;
  }
  if (t.scale_regimes.length && !t.scale_regimes.includes(scale)) {
    return `No documented coverage for ${scale}. Listed regimes include ${t.scale_regimes.join(", ")}.`;
  }
}
function compareNames(a: TechniqueCard, b: TechniqueCard) {
  return a.name.localeCompare(b.name, "en") || a.id.localeCompare(b.id, "en");
}
function integer(value: number | undefined, fallback: number) {
  return value !== undefined && Number.isFinite(value) ? Math.trunc(value) : fallback;
}

export class TechniqueIndex {
  private cards: TechniqueCard[];
  private byId: Map<string, TechniqueCard>;
  private text = new Map<string, ReturnType<typeof fields>>();
  private extra: (id: string) => Extra;

  constructor(cards: TechniqueCard[], extra: (id: string) => Extra) {
    this.cards = cards;
    this.byId = new Map(cards.map(t => [t.id, t]));
    this.extra = extra;
  }

  private filter(p: SearchParams & SetupParams) {
    const categories = selections(p.category);
    const excluded = selections(p.exclude_categories);
    const excludedIds = new Set(selections(p.exclude_ids));
    const scopes = selections(p.blast_radius);
    const excludedScopes = selections(p.exclude_blast_radius);
    const hasCategory = (t: TechniqueCard, id: string) => t.category === id || t.secondary_categories.includes(id);
    const modality = p.modality?.toLowerCase();
    return this.cards.filter(t =>
      !excludedIds.has(t.id) && supportsBackend(t.hardware_backends, p.backend)
      && (!categories.length || categories.some(id => hasCategory(t, id)))
      && !excluded.some(id => hasCategory(t, id))
      && (!modality || t.modalities.includes(modality) || t.modalities.includes("modality-agnostic"))
      && (!p.scale || t.scale_regimes.includes(p.scale.toLowerCase()))
      && (!p.axis || t.optimizes.includes(p.axis.toLowerCase()))
      && (!p.symptom || t.symptoms_addressed.includes(p.symptom.toLowerCase()))
      && (!p.tier || t.evidence_tier === p.tier)
      && (!p.verdict || t.scaling_verdict === p.verdict)
      && (!scopes.length || scopes.includes(t.blast_radius))
      && !excludedScopes.includes(t.blast_radius)
      && (!p.step_overhead || t.step_overhead === p.step_overhead.toLowerCase())
      && (!Number.isFinite(p.era_min) || t.era >= p.era_min!)
      && (!Number.isFinite(p.era_max) || t.era <= p.era_max!));
  }

  searchTechniques(params: SearchParams) {
    const query = params.q ?? "";
    const terms = concepts(query);
    const hint = terms.map(([term]) => scaleHints.get(term)).find(Boolean);
    const specific = terms.filter(([term]) => !scaleHints.has(term) && !genericTerms.has(term));
    const generalLM = !params.modality && !specific.length && terms.some(([term]) => term.startsWith("language model"));
    // Keep literal searches intact. In longer prompts, context words must not
    // exclude a strong match or outvote a rare phrase in a title.
    const groups = specific.length ? specific : terms;
    const candidates = this.filter(params);
    const scores = new Map<string, number>();
    let items = candidates;
    if (groups.length) {
      const exactId = tokenize(query);
      items = [];
      const frequency = groups.map(() => 0);
      const matches = candidates.map(t => {
        let entry = this.text.get(t.id);
        if (!entry) {
          entry = fields(t, this.extra(t.id));
          this.text.set(t.id, entry);
        }
        const { text, names } = entry;
        const hits = groups.map((group, i) => {
          const hit = conceptScore(text, group) + (names.includes(group[0]) ? 45 : 0);
          if (hit) frequency[i]++;
          const primary = group.some(term => {
            const needle = " " + term + " ";
            return text[0].includes(needle) || text[1].includes(needle) || names.includes(term);
          });
          return { hit, primary };
        });
        return { t, hits };
      });
      // BM25 inverse document frequency within the selected facets.
      const idf = frequency.map(n => Math.log(1 + (candidates.length - n + 0.5) / (n + 0.5)));
      for (const { t, hits } of matches) {
        const matched = hits.filter(h => h.hit > 0).length;
        if (!matched) continue;
        const coverage = matched / groups.length;
        // Reward rare identity matches more than related terms in prose.
        const score = hits.reduce((sum, { hit, primary }, i) =>
          sum + (hit + (primary ? 12 * idf[i] : 0)) * idf[i], 0);
        const scaleBoost = !params.scale && hint && t.scale_regimes.includes(hint) ? 1.25 : 1;
        const domainBoost = generalLM && !t.modalities.includes("text") && !t.modalities.includes("modality-agnostic") ? 0.5 : 1;
        scores.set(t.id, tokenize(t.id) === exactId ? Number.MAX_SAFE_INTEGER
          : score * scaleBoost * domainBoost * (0.35 + 0.65 * coverage ** 2));
        items.push(t);
      }
    }
    items.sort((a, b) => {
      switch (params.sort) {
        case "name": return compareNames(a, b);
        case "oldest": return a.era - b.era || compareNames(a, b);
        case "newest": return b.era - a.era || compareNames(a, b);
        case "tier": break;
        default:
          if (groups.length) return scores.get(b.id)! - scores.get(a.id)! || tier(a) - tier(b)
            || scales(b) - scales(a) || b.era - a.era || compareNames(a, b);
      }
      return tier(a) - tier(b) || b.era - a.era || compareNames(a, b);
    });
    const offset = Math.max(0, integer(params.offset, 0));
    const limit = Math.min(1000, Math.max(1, integer(params.limit, 50)));
    return { total: items.length, items: items.slice(offset, offset + limit) };
  }

  recommendForSetup(params: SetupParams): ReturnType<CatalogStore["recommendForSetup"]> {
    const limit = Math.min(25, Math.max(1, integer(params.limit, 10)));
    const setup = { ...params, limit, budget_mode: params.budget_mode ?? "balanced" };
    const scale = params.scale?.toLowerCase();
    const rank = (t: TechniqueCard) => {
      const mismatch = scaleMismatch(t, scale);
      // One evidence tier of penalty, applied once even when both signals agree.
      const costly = t.trades_off.includes("systems-throughput") || t.step_overhead === "high-unless-fused";
      const penalty = setup.budget_mode === "wall-clock" && costly ? 2 : 0;
      return tier(t) * 2 + (mismatch ? 10 : 0) - scales(t) + penalty;
    };
    const candidates = this.filter(setup).sort((a, b) =>
      rank(a) - rank(b) || b.observation_count - a.observation_count || compareNames(a, b));
    const recommendations: TechniqueCard[] = [];
    const skipped_conflicts: Array<{ id: string; conflicts_with: string[] }> = [];
    const categories = new Set<string>();
    const deferred: TechniqueCard[] = [];
    function consider(t: TechniqueCard) {
      const conflicts_with = recommendations.filter(p =>
        p.edges.conflicts_with.includes(t.id) || t.edges.conflicts_with.includes(p.id)).map(p => p.id);
      if (conflicts_with.length) skipped_conflicts.push({ id: t.id, conflicts_with });
      else {
        recommendations.push(t);
        categories.add(t.category);
      }
    }
    for (const t of candidates) {
      if (setup.diverse_categories && categories.has(t.category)) deferred.push(t);
      else consider(t);
      if (recommendations.length === limit) break;
    }
    // Preserve rank order and check against the entire first pass, including later picks.
    for (const t of deferred) {
      if (recommendations.length === limit) break;
      consider(t);
    }
    const stack_check = this.checkStack(recommendations.map(t => t.id), params.backend, scale);
    return { setup, recommendations, stack_check, skipped_conflicts };
  }

  checkStack(ids: string[], backend?: string, scale?: string): ReturnType<CatalogStore["checkStack"]> {
    const unique = [...new Set(ids.map(id => id.trim()).filter(Boolean))];
    const checked_ids = unique.filter(id => this.byId.has(id));
    const unknown_ids = unique.filter(id => !this.byId.has(id));
    const selected = new Set(checked_ids);
    const conflicts = [];
    const missing_prerequisites = [];
    const active_synergies = [];
    const scale_warnings = [];
    const backend_warnings = [];
    const seen = new Set<string>();
    for (const id of checked_ids) {
      const t = this.byId.get(id)!;
      for (const rel of ["conflicts_with", "synergizes_with"] as const) {
        for (const dst of t.edges[rel]) {
          if (!selected.has(dst)) continue;
          const [a, b] = [id, dst].sort();
          const key = [rel, a, b].join("|");
          if (seen.has(key)) continue;
          seen.add(key);
          if (rel === "conflicts_with") conflicts.push({ a, b, direction: a + " conflicts_with " + b });
          else active_synergies.push({ a, b });
        }
      }
      for (const requires of t.edges.requires) {
        const dst = this.byId.get(requires);
        if (dst && !selected.has(requires)) {
          missing_prerequisites.push({ technique: id, requires, requires_name: dst.name });
        }
      }
      const reason = scaleMismatch(t, scale);
      if (reason || ["small-scale-only", "untested-at-scale"].includes(t.scaling_verdict) || tier(t) >= 4) {
        scale_warnings.push({
          id, verdict: t.scaling_verdict, evidence_tier: t.evidence_tier,
          ...(reason && { requested_scale: scale, reason }),
        });
      }
      if (backend && !supportsBackend(t.hardware_backends, backend)) {
        backend_warnings.push({
          id, required_backends: t.hardware_backends, requested_backend: backend,
          reason: id + " requires " + t.hardware_backends.join(" or ") + " and is incompatible with " + backend + ".",
        });
      }
    }
    type Pair = { a: string; b: string };
    const compare = (x: Pair, y: Pair) => x.a.localeCompare(y.a, "en") || x.b.localeCompare(y.b, "en");
    conflicts.sort(compare);
    active_synergies.sort(compare);
    missing_prerequisites.sort((x, y) => x.technique.localeCompare(y.technique, "en") || x.requires.localeCompare(y.requires, "en"));
    return { checked_ids, unknown_ids, conflicts, missing_prerequisites, active_synergies, scale_warnings, backend_warnings };
  }
}
