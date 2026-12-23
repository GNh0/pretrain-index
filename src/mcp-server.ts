import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { WebStandardStreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/webStandardStreamableHttp.js";
import { z } from "zod";
import type { CatalogStore, StaticAssetProvider } from "./store.ts";

const READ_ONLY_ANNOTATIONS = {
  readOnlyHint: true,
  destructiveHint: false,
  idempotentHint: true,
  openWorldHint: false,
} as const;

function jsonResult(data: unknown) {
  return {
    content: [{ type: "text" as const, text: JSON.stringify(data, null, 2) }],
  };
}

function errorResult(message: string) {
  return {
    isError: true,
    content: [{ type: "text" as const, text: message }],
  };
}

export function createMcpServer(store: CatalogStore, assets?: StaticAssetProvider): McpServer {
  const server = new McpServer({
    name: "pretrain-index",
    version: "0.6.0",
  });

  // --- Tools ---
  const backend = z.string().optional().describe("Hardware backend ID from get_manifest, e.g. apple-mlx or cuda-hopper-blackwell");

  server.registerTool(
    "get_manifest",
    {
      title: "Get Taxonomy & Corpus Manifest",
      description:
        "Fetch the compact pretrain-index manifest: all 8 pillars, 27 categories, 9 modalities, hardware backends, scale regimes, optimization axes, evidence tiers, diagnostic symptoms, and live corpus counts. Call this first when exploring unfamiliar filters.",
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
      description:
        "Ranked full-text search and multi-facet filtering across all 357+ pre-training techniques spanning text, vision, audio, video, native multimodal, world models, robotics/VLA, and bio/scientific pre-training.",
      inputSchema: {
        q: z.string().optional().describe("Full-text query (e.g. 'logit explosion', 'rectified flow', 'muon')"),
        backend,
        category: z.string().optional().describe("Category slug (e.g. 'attention-mechanisms', 'scientific-robotics')"),
        modality: z
          .string()
          .optional()
          .describe("Modality slug: text, vision, audio, video, multimodal, world-models, robotics-action, bio-scientific"),
        scale: z.string().optional().describe("Scale regime: tiny-speedrun, small-mid, large, frontier"),
        axis: z
          .string()
          .optional()
          .describe("Optimization axis: sample-efficiency, compute-efficiency, systems-throughput, stability, downstream-inference"),
        tier: z
          .string()
          .optional()
          .describe("Evidence tier: T1_replicated_ablation, T2_single_ablation, T3_production_adopted, T4_practitioner_lore, T5_hypothesis_untested"),
        verdict: z
          .string()
          .optional()
          .describe("Scaling verdict: scales-up, small-scale-only, large-scale-only, regime-dependent, untested-at-scale"),
        blast_radius: z
          .string()
          .optional()
          .describe("Blast radius: config-only, local-module, optimizer-loop, distributed-kernel, data-pipeline"),
        symptom: z.string().optional().describe("Failure symptom slug (e.g. 'loss-spike', 'logit-explosion')"),
        era_min: z.number().int().optional().describe("Minimum introduction year"),
        era_max: z.number().int().optional().describe("Maximum introduction year"),
        sort: z.enum(["relevance", "newest", "oldest", "tier", "name"]).optional(),
        limit: z.number().int().min(1).max(1000).optional().describe("Max results (default 50, max 1000)"),
        offset: z.number().int().min(0).optional(),
      },
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async args => jsonResult(store.searchTechniques(args)),
  );

  server.registerTool(
    "get_technique",
    {
      title: "Get Full Technique Specification",
      description:
        "Retrieve the complete specification for a single pre-training technique: full Markdown guide, clean-room pseudocode, practitioner gotchas, knobs, 100-step smoke test, verified empirical observations, 1-hop lite-graph neighborhood, and recipes using it.",
      inputSchema: {
        id: z.string().min(2).describe("Exact technique ID slug (e.g. 'qk-norm', 'muon-optimizer', 'vla-action-tokenization-and-chunking')"),
      },
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async ({ id }) => {
      const item = store.getTechnique(id);
      if (!item) return errorResult(`Technique "${id}" not found. Use search_techniques to find valid IDs.`);
      return jsonResult(item);
    },
  );

  server.registerTool(
    "check_stack",
    {
      title: "Check Technique Stack Compatibility",
      description:
        "Validate a proposed combination of pre-training techniques against the lite-graph. Detects conflicts_with collisions, missing requires prerequisites, active synergizes_with pairs, and small-scale-only / low-evidence warnings before launching GPU runs.",
      inputSchema: {
        backend,
        ids: z
          .array(z.string().min(2))
          .min(1)
          .describe("List of technique IDs to validate together (e.g. ['muon-optimizer', 'qk-norm', 'fp8-blockwise-training'])"),
      },
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async ({ ids, backend }) => jsonResult(store.checkStack(ids, backend)),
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
      if (!lineage) return errorResult(`Technique "${id}" not found.`);
      return jsonResult(lineage);
    },
  );

  server.registerTool(
    "diagnose_symptom",
    {
      title: "Diagnose Training Failure Symptom",
      description:
        "Given a live pre-training failure symptom (e.g. loss-spike, logit-explosion, grad-norm-explosion, moe-router-collapse, fp8-fp4-underflow-nan, slow-convergence, long-context-degradation), return ranked interventions and matching triage playbooks.",
      inputSchema: {
        symptom: z.string().min(2).describe("Symptom slug (e.g. 'loss-spike', 'logit-explosion', 'moe-router-collapse')"),
        scale: z.string().optional().describe("Optional scale regime filter: tiny-speedrun, small-mid, large, frontier"),
      },
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async ({ symptom, scale }) => jsonResult(store.diagnoseSymptom(symptom, scale)),
  );

  server.registerTool(
    "list_recipes",
    {
      title: "List Composed Pre-training Recipes",
      description:
        "List all 39+ end-to-end composed pre-training stacks across eras, scales, and modalities (2017 Transformer through GPT-3, Chinchilla, Llama 3/4, DeepSeek-V3/V3.2/V4, Qwen 3, Kimi K2/K3, Gemma 3/4, MiniMax-01/M2, GLM-4.5/5, Nemotron-H/3, OLMo 2/3, SmolLM 3, modded-nanogpt 2026, SD3/Flux, Wan 2.1, LTX-2, SolarWM, V-JEPA 2, Moshi, π0 VLA, Evo 2).",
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
      if (!recipe) return errorResult(`Recipe "${id}" not found. Call list_recipes to see valid IDs.`);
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
      description:
        "Retrieve step-by-step triage checklists and pre-training hill-climbing playbooks (loss spike triage, FP8/FP4 migration, MoE router collapse recovery, multimodal early-fusion stability, diffusion/flow-matching checklist, proxy-to-scale HP transfer).",
      inputSchema: {
        id: z.string().optional().describe("Optional playbook ID to fetch a single playbook"),
      },
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async ({ id }) => {
      if (id) {
        const pb = store.getPlaybook(id);
        if (!pb) return errorResult(`Playbook "${id}" not found.`);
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
      description:
        "List all 25 frontier AI lab dossiers (Google DeepMind, Anthropic, OpenAI, NVIDIA, Meta FAIR/MSL, DeepSeek, Moonshot Kimi, Prime Intellect, Hugging Face, Mistral, Zhipu GLM, MiniMax, Alibaba Qwen, xAI/SpaceXSI, ByteDance Seed, AllenAI OLMo, Apple, Microsoft, Cohere, Swiss AI, AWS, IBM, TII, Databricks, Open Speedruns) with their training accelerators, interconnect topologies, sub-dossier counts, and signature pre-training techniques. Filter optionally by keyword, accelerator (e.g. 'TPU', 'Trainium', 'GB200', 'GB300', 'Vera Rubin', 'H800', 'MI300X', 'Maia', 'RoCEv2'), or openness tier.",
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
      description:
        "Retrieve the full pre-training dossier for a specific frontier lab including cluster hardware fleets, interconnect topologies, modular per-model/cluster sub-dossiers (documents[]), niche pre-training tricks, failure ops lessons, disclosure boundaries, linked technique IDs, recipes, and verified primary sources.",
      inputSchema: {
        id: z.string().min(2).describe("Lab ID slug (e.g. 'google-deepmind', 'anthropic', 'openai', 'deepseek', 'nvidia', 'meta-fair')"),
      },
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async ({ id }) => {
      const lab = store.getLab(id);
      if (!lab) return errorResult(`Lab "${id}" not found. Call list_labs to see valid IDs.`);
      return jsonResult(lab);
    },
  );

  server.registerTool(
    "recommend_for_setup",
    {
      title: "Recommend a Pre-training Stack",
      description: "Rank compatible techniques by evidence and scaling verdict. Returns a conflict-free stack, missing prerequisites and skipped conflicts.",
      inputSchema: {
        backend,
        scale: z.string().optional(),
        modality: z.string().optional(),
        axis: z.string().optional(),
        symptom: z.string().optional(),
        limit: z.number().int().min(1).max(25).optional().describe("Number of recommendations (default 10)"),
      },
      annotations: READ_ONLY_ANNOTATIONS,
    },
    async args => jsonResult(store.recommendForSetup(args)),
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
