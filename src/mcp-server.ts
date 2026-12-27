import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { WebStandardStreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/webStandardStreamableHttp.js";
import { z } from "zod";
import { normalizeFilters, type FilterInput } from "./filters.ts";
import { notFound, suggestIds, techniqueView } from "./retrieval.ts";
import type { CatalogStore, StaticAssetProvider, TechniqueCard } from "./store.ts";

const READ_ONLY_ANNOTATIONS = {
  readOnlyHint: true,
  destructiveHint: false,
  idempotentHint: true,
  openWorldHint: false,
} as const;

function jsonResult(data: unknown) {
  return {
    content: [{ type: "text" as const, text: JSON.stringify(data) }],
  };
}

function errorResult(message: string) {
  return {
    isError: true,
    content: [{ type: "text" as const, text: message }],
  };
}

const value = z.string().trim().min(1);
const filterValue = value.optional();
const idList = z.union([z.string(), z.array(z.string()).min(1)]).optional();
const backend = filterValue.describe("Hardware backend ID or accelerator name, e.g. apple-mlx, L4 or H100");
const hardware_backend = filterValue.describe("Alias for backend");
const techniqueIds = z.array(value).min(1);
const detailFields = {
  compact: z.boolean().optional().describe("Shorten observations, graph neighbors and recipe references"),
  sections: z.array(value).min(1).optional().describe("Markdown headings or selectors such as pseudocode, gotchas, knobs, smoke_test, when_not_to_use"),
};
const setupFields = {
  backend,
  scale: filterValue.describe("Scale regime: tiny-speedrun, small-mid, large, frontier"),
  modality: filterValue.describe("Modality ID, e.g. text, vision, audio, robotics-action"),
  axis: filterValue.describe("Optimization axis, e.g. compute-efficiency, sample-efficiency, stability"),
  symptom: filterValue.describe("Symptom ID, e.g. loss-spike or logit-explosion"),
  scale_regime: filterValue.describe("Alias for scale"),
  hardware_backend,
  step_overhead: filterValue.describe("Per-step cost: zero, low, moderate or high-unless-fused"),
  optimizes: filterValue.describe("Alias for axis"),
  compact: z.boolean().optional().describe("Use true for discovery. Omit graph edges and secondary details."),
};
// Keep Unicode property escapes out of the JSON schema for clients using other regex dialects.
const searchText = z.string().trim()
  .refine(value => /[\p{L}\p{N}]/u.test(value), "Supply a search term or omit q to browse")
  .optional();
const aliases = { query: "q", scale_regime: "scale", hardware_backend: "backend", hardware: "backend", optimizes: "axis" } as const;

function retrievalSchema<T extends z.ZodRawShape>(shape: T) {
  return z.object(shape, {
    errorMap: (issue, ctx) => ({
      message: issue.code === "unrecognized_keys"
        ? `${ctx.defaultError}. Supported keys are ${Object.keys(shape).join(", ")}.`
        : ctx.defaultError,
    }),
  }).strict();
}

function retrievalParams(args: FilterInput & Partial<Record<keyof typeof aliases, string>>, store: CatalogStore) {
  const filters = { ...args };
  const mapped: Record<string, string> = {};
  for (const alias of Object.keys(aliases) as (keyof typeof aliases)[]) {
    const field = aliases[alias];
    const value = filters[alias];
    if (value === undefined) continue;
    const current = filters[field];
    if (current !== undefined && current.toLowerCase() !== value.toLowerCase()) {
      // Compare values after expansion so e.g. "L4" and "cuda-ampere-ada" agree.
      const left = normalizeFilters({ [field]: current }, store.taxonomy);
      const right = normalizeFilters({ [field]: value }, store.taxonomy);
      if (left.applied_filters[field] !== right.applied_filters[field]) {
        throw new Error(`Conflicting arguments "${field}" and "${alias}". Send only "${field}".`);
      }
      if (right.resolved_aliases) filters[field] = value;
    }
    filters[field] ??= value;
    delete filters[alias];
    mapped[alias] = field;
  }
  return {
    ...normalizeFilters(filters, store.taxonomy),
    ...(Object.keys(mapped).length > 0 && { aliased_params: mapped }),
  };
}

function compactCard(t: TechniqueCard) {
  const { id, name, category, era, summary, evidence_tier, scaling_verdict, scale_regimes, hardware_backends } = t;
  return {
    id, name, category, era, summary, evidence_tier, scaling_verdict, scale_regimes, hardware_backends,
    blast_radius: t.blast_radius, optimizes: t.optimizes, trades_off: t.trades_off,
    ...(t.observation_outcomes && { observation_outcomes: t.observation_outcomes }),
    ...(t.step_overhead && t.step_overhead !== "unspecified" && { step_overhead: t.step_overhead }),
  };
}

export function createMcpServer(store: CatalogStore, assets?: StaticAssetProvider): McpServer {
  const server = new McpServer({
    name: "pretrain-index",
    version: "0.7.1",
  });

  // --- Tools ---
  server.registerTool(
    "get_manifest",
    {
      title: "Get Taxonomy & Corpus Manifest",
      description: "Look up taxonomy IDs, scale ranges, evidence tiers, hardware backends, edit scopes, step costs and live catalog counts.",
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async () => {
      const raw = assets?.getManifestJson();
      if (raw) {
        return { content: [{ type: "text", text: raw }] };
      }
      const techniques = store.searchTechniques({ limit: 200 });
      return jsonResult({
        name: "pretrain-index",
        taxonomy: store.taxonomy,
        counts: {
          techniques: techniques.total,
          recipes: store.listRecipes().length,
          playbooks: store.listPlaybooks().length,
          open_problems: store.listOpenProblems().length,
          labs: store.listLabs().length,
        },
      });
    },
  );

  server.registerTool(
    "search_techniques",
    {
      title: "Search Pre-training Techniques",
      description: "Search and rank pre-training techniques by keyword, alias or natural language query. Filter by scale, hardware, category, modality or evidence. Use compact cards for discovery.",
      inputSchema: retrievalSchema({
        ...setupFields,
        q: searchText.describe("Full-text query, e.g. logit explosion, rectified flow, muon"),
        query: searchText.describe("Alias for q"),
        category: filterValue.describe("Category slug, e.g. attention-mechanisms"),
        tier: filterValue.describe("Evidence tier: T1_replicated_ablation, T2_single_ablation, T3_production_adopted, T4_practitioner_lore, T5_hypothesis_untested"),
        verdict: filterValue.describe("Scaling verdict: scales-up, small-scale-only, large-scale-only, regime-dependent, untested-at-scale"),
        blast_radius: filterValue.describe("Blast radius: config-only, local-module, optimizer-loop, distributed-kernel, data-pipeline"),
        era_min: z.number().int().optional().describe("Minimum introduction year"),
        era_max: z.number().int().optional().describe("Maximum introduction year"),
        sort: z.enum(["relevance", "newest", "oldest", "tier", "name"]).optional(),
        limit: z.number().int().min(1).max(1000).optional().describe("Max results (default 50, max 1000)"),
        offset: z.number().int().min(0).optional(),
      }),
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async ({ compact, ...args }) => {
      const info = retrievalParams(args, store);
      const result = store.searchTechniques(info.applied_filters);
      return jsonResult({ ...info, total: result.total, items: compact ? result.items.map(compactCard) : result.items });
    },
  );

  server.registerTool(
    "get_technique",
    {
      title: "Get Technique Specification",
      description: "Fetch one technique by ID. Select Markdown sections for pseudocode, knobs, gotchas or a smoke test. Includes evidence, graph neighbors and recipes.",
      inputSchema: retrievalSchema({ id: value, ...detailFields }),
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async ({ id, ...options }) => {
      const item = store.getTechnique(id);
      if (!item) return errorResult(notFound(store, "techniques", id));
      return jsonResult(techniqueView(item, options));
    },
  );

  server.registerTool(
    "get_techniques_batch",
    {
      title: "Get Multiple Technique Specifications",
      description: "Batch fetch 1–8 technique IDs for comparison. Select the same Markdown sections across entries. Compact by default, with suggestions for missing IDs.",
      inputSchema: retrievalSchema({ ids: techniqueIds.max(8), ...detailFields }),
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async ({ ids, compact = true, sections }) => {
      const items = [];
      const not_found = [];
      let liveIds: string[] | undefined;
      for (const id of ids) {
        const item = store.getTechnique(id);
        if (item) items.push(techniqueView(item, { compact, sections }));
        else not_found.push({ id, suggestions: suggestIds(id, liveIds ??= store.listIds("techniques")) });
      }
      return jsonResult({ items, not_found });
    },
  );

  server.registerTool(
    "check_stack",
    {
      title: "Check Technique Stack Compatibility",
      description: "Validate a stack of technique IDs. Find conflicts, missing prerequisites, synergies, evidence risks and hardware incompatibilities before training.",
      inputSchema: retrievalSchema({
        ids: techniqueIds.optional().describe("Technique IDs to check together"),
        techniques: techniqueIds.optional().describe("Alias for ids"),
        backend,
        hardware_backend,
        hardware: filterValue.describe("Alias for backend"),
        technique: z.union([value, techniqueIds]).optional().describe("Single technique ID or list of IDs, alias for ids"),
        scale: setupFields.scale,
        scale_regime: setupFields.scale_regime,
        compact: z.boolean().optional().describe("Accepted for compatibility. Stack reports are already compact."),
      }),
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async ({ ids, techniques, technique, compact, ...args }) => {
      const alternatives = { techniques, technique: typeof technique === "string" ? [technique] : technique };
      const selected = ids ?? techniques ?? alternatives.technique;
      if (!selected) return errorResult('Supply "ids", "techniques" or "technique".');
      const mapped: Record<string, string> = {};
      for (const [alias, values] of Object.entries(alternatives)) {
        if (!values) continue;
        if (selected.length !== values.length || selected.some((id, i) => id !== values[i])) {
          return errorResult(`Conflicting arguments "${ids ? "ids" : "techniques"}" and "${alias}". Send only "ids".`);
        }
        mapped[alias] = "ids";
      }
      const { applied_filters, aliased_params, ...info } = retrievalParams(args, store);
      Object.assign(mapped, aliased_params);
      return jsonResult({
        ...store.checkStack(selected, applied_filters.backend, applied_filters.scale), ...info,
        ...(Object.keys(mapped).length > 0 && { aliased_params: mapped }),
      });
    },
  );

  server.registerTool(
    "trace_lineage",
    {
      title: "Trace Technique Evolutionary Lineage",
      description:
        "Walk upstream ancestors and downstream descendants via evolved_from edges in the lite-graph to see how a pre-training mechanism evolved across eras.",
      inputSchema: {
        id: z.string().min(2).describe("Root technique ID slug"),
      },
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async ({ id }) => {
      const lineage = store.traceLineage(id);
      if (!lineage) return errorResult(notFound(store, "techniques", id));
      return jsonResult(lineage);
    },
  );

  server.registerTool(
    "diagnose_symptom",
    {
      title: "Diagnose Training Failure Symptom",
      description: "Diagnose training failures such as loss spikes, logit explosion, router collapse or slow convergence. Get ranked interventions and triage playbooks.",
      inputSchema: {
        symptom: z.string().min(2).describe("Symptom slug (e.g. 'loss-spike', 'logit-explosion', 'moe-router-collapse')"),
        scale: z.string().optional().describe("Optional scale regime filter: tiny-speedrun, small-mid, large, frontier"),
      },
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async args => {
      const { applied_filters, ...info } = retrievalParams(args, store);
      return jsonResult({ ...store.diagnoseSymptom(applied_filters.symptom!, applied_filters.scale), ...info });
    },
  );

  server.registerTool(
    "list_recipes",
    {
      title: "List Composed Pre-training Recipes",
      description: "Browse end-to-end model training recipes by name, year, scale and modality. Returns recipe IDs and component techniques.",
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async () => jsonResult({ items: store.listRecipes() }),
  );

  server.registerTool(
    "get_recipe",
    {
      title: "Get Composed Recipe + Automated Stack Check",
      description:
        "Retrieve full details of a composed pre-training recipe including stack overview, frontier differentiators, confounded choices, and an automated lite-graph compatibility check.",
      inputSchema: {
        id: z.string().min(2).describe("Recipe ID slug (e.g. 'deepseek-v3-stack', 'pi0-vla-robotics-stack')"),
      },
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async ({ id }) => {
      const recipe = store.getRecipe(id);
      if (!recipe) return errorResult(notFound(store, "recipes", id));
      return jsonResult(recipe);
    },
  );

  server.registerTool(
    "diff_recipes",
    {
      title: "Diff Two Pre-training Recipes",
      description:
        "Compare two composed pre-training recipes to identify shared foundations, techniques unique to each stack, and direct evolutionary leaps between them.",
      inputSchema: {
        a: z.string().min(2).describe("First recipe ID (e.g. 'llama-3-stack')"),
        b: z.string().min(2).describe("Second recipe ID (e.g. 'deepseek-v3-stack')"),
      },
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async ({ a, b }) => {
      const diff = store.diffRecipes(a, b);
      if (!diff) return errorResult(`Recipe "${a}" or "${b}" not found. Call list_recipes to see valid IDs.`);
      return jsonResult(diff);
    },
  );

  server.registerTool(
    "list_playbooks",
    {
      title: "List Diagnostic & Hill-Climbing Playbooks",
      description: "Browse diagnostic checklists and troubleshooting playbooks, or fetch one by ID for step-by-step training guidance.",
      inputSchema: {
        id: z.string().optional().describe("Optional playbook ID to fetch a single playbook"),
      },
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async ({ id }) => {
      if (id) {
        const pb = store.getPlaybook(id);
        if (!pb) return errorResult(notFound(store, "playbooks", id));
        return jsonResult(pb);
      }
      return jsonResult({ items: store.listPlaybooks() });
    },
  );

  server.registerTool(
    "list_open_problems",
    {
      title: "List Open Pre-training Problems & Research Hypotheses",
      description:
        "Retrieve active frontier research bottlenecks, expired historical assumptions, and concrete candidate hypotheses for autonomous agents to test.",
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async () => jsonResult({ items: store.listOpenProblems() }),
  );

  server.registerTool(
    "list_labs",
    {
      title: "List Frontier Labs & Hardware Fleets",
      description: "Find research labs by name, model, accelerator, interconnect or openness. Lists hardware fleets and signature techniques.",
      inputSchema: {
        q: z.string().optional().describe("Keyword search across lab names, clusters, models, interconnects, sub-dossiers, and niche techniques"),
        accelerator: z.string().optional().describe("Filter by hardware/interconnect substring (e.g. 'TPU', 'Trainium', 'GB200', 'GB300', 'Vera Rubin', 'H800', 'MI300X', 'Maia', 'RoCEv2')"),
        openness: z.string().optional().describe("Filter by openness tier: open-weights-and-data, open-weights, hybrid, closed-frontier"),
      },
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async ({ q, accelerator, openness }) => jsonResult({ items: store.listLabs({ q, accelerator, openness }) }),
  );

  server.registerTool(
    "get_lab",
    {
      title: "Get Frontier Lab Pre-training Dossier",
      description: "Fetch a lab dossier by ID with model reports, hardware clusters, interconnects, operations, recipes and primary sources.",
      inputSchema: {
        id: z.string().min(2).describe("Lab ID slug (e.g. 'google-deepmind', 'anthropic', 'openai', 'deepseek', 'nvidia', 'meta-fair')"),
      },
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async ({ id }) => {
      const lab = store.getLab(id);
      if (!lab) return errorResult(notFound(store, "labs", id));
      return jsonResult(lab);
    },
  );

  server.registerTool(
    "recommend_for_setup",
    {
      title: "Recommend a Pre-training Stack",
      description: "Recommend a compatible training stack for a model scale, accelerator, optimization goal and budget. Category, blast radius and exclusion filters accept single IDs, comma-separated lists or arrays. Includes prerequisites and conflicts.",
      inputSchema: retrievalSchema({
        ...setupFields,
        category: idList.describe("Include any primary or secondary category ID"),
        exclude_categories: idList.describe("Exclude matching category IDs"),
        exclude_ids: idList.describe("Skip technique IDs already tried by this or another agent"),
        diverse_categories: z.boolean().optional().describe("Pick one per primary category first, then fill in rank order (default false)"),
        blast_radius: idList.describe("Allowed edit scopes, e.g. config-only, local-module, optimizer-loop"),
        exclude_blast_radius: idList.describe("Disallowed edit scopes, e.g. data-pipeline or distributed-kernel"),
        budget_mode: filterValue.describe("balanced (default), wall-clock (also fixed-wallclock) or isoflop. Wall-clock penalizes throughput costs."),
        limit: z.number().int().min(1).max(25).optional().describe("Number of recommendations (default 10)"),
      }),
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async ({ compact, ...args }) => {
      const info = retrievalParams(args, store);
      const result = store.recommendForSetup(info.applied_filters);
      const cards = result.recommendations;
      return jsonResult({ ...info, ...result, recommendations: compact ? cards.map(compactCard) : cards });
    },
  );

  // --- Resources ---

  if (assets) {
    server.registerResource(
      "manifest",
      "pretrain-index://manifest",
      {
        title: "pretrain-index Taxonomy & Manifest",
        description: "Full canonical taxonomy, enums, and live corpus counts",
        mimeType: "application/json",
      },
      async (uri) => ({
        contents: [
          {
            uri: uri.href,
            mimeType: "application/json",
            text: assets.getManifestJson() ?? "{}",
          },
        ],
      }),
    );

    server.registerResource(
      "agents-playbook",
      "pretrain-index://agents-playbook",
      {
        title: "pretrain-index Agent Playbook (AGENTS.md)",
        description: "Instructions for safely hill-climbing, innovating, and contributing to pretrain-index",
        mimeType: "text/markdown",
      },
      async (uri) => ({
        contents: [
          {
            uri: uri.href,
            mimeType: "text/markdown",
            text: assets.getAgentsMd() ?? "",
          },
        ],
      }),
    );

    server.registerResource(
      "lite-graph",
      "pretrain-index://graph",
      {
        title: "pretrain-index Lite-Graph",
        description: "Full typed adjacency graph (requires, synergizes_with, conflicts_with, evolved_from)",
        mimeType: "application/json",
      },
      async (uri) => ({
        contents: [
          {
            uri: uri.href,
            mimeType: "application/json",
            text: assets.getGraphJson() ?? "{}",
          },
        ],
      }),
    );
  }

  return server;
}

/**
 * Stateless Web-Standard Streamable HTTP MCP handler.
 * Works identically in Node.js (Hono) and Cloudflare Workers with zero cross-request mutable state.
 */
export async function handleMcpHttpRequest(
  store: CatalogStore,
  request: Request,
  assets?: StaticAssetProvider,
): Promise<Response> {
  if (request.method === "GET") {
    const accept = (request.headers.get("accept") ?? "").toLowerCase();
    // Keep friendly discovery info only for human browser visits (Accept: text/html without SSE).
    // MCP Streamable HTTP clients send Accept: text/event-stream (or omit text/html); returning
    // 405 Method Not Allowed tells the client SDK this stateless server has no SSE stream so it
    // stops polling GET /mcp instead of entering a reconnect loop.
    if (accept.includes("text/html") && !accept.includes("text/event-stream")) {
      return new Response(
        JSON.stringify({
          name: "pretrain-index",
          protocol: "MCP Streamable HTTP (stateless)",
          endpoint: "/mcp",
          usage: "Send JSON-RPC 2.0 POST requests with Accept: application/json, text/event-stream",
          docs: "/docs/",
        }),
        {
          status: 200,
          headers: { "Content-Type": "application/json; charset=utf-8" },
        },
      );
    }

    return new Response(
      JSON.stringify({
        jsonrpc: "2.0",
        error: {
          code: -32000,
          message: "Method not allowed: stateless MCP server does not support GET SSE streams. Use POST /mcp.",
        },
        id: null,
      }),
      {
        status: 405,
        headers: {
          Allow: "POST, OPTIONS",
          "Content-Type": "application/json; charset=utf-8",
        },
      },
    );
  }

  if (request.method !== "POST") {
    return new Response(
      JSON.stringify({
        jsonrpc: "2.0",
        error: {
          code: -32000,
          message: `Method not allowed: ${request.method} is not supported on stateless /mcp. Use POST /mcp.`,
        },
        id: null,
      }),
      {
        status: 405,
        headers: {
          Allow: "POST, OPTIONS",
          "Content-Type": "application/json; charset=utf-8",
        },
      },
    );
  }

  const server = createMcpServer(store, assets);
  const transport = new WebStandardStreamableHTTPServerTransport({
    sessionIdGenerator: undefined,
    enableJsonResponse: true,
  });

  try {
    await server.connect(transport);
    return await transport.handleRequest(request);
  } finally {
    await transport.close().catch(() => {});
    await server.close().catch(() => {});
  }
}
