import { createRoute, OpenAPIHono, z } from "@hono/zod-openapi";
import { Scalar } from "@scalar/hono-api-reference";
import { cors } from "hono/cors";
import { handleMcpHttpRequest } from "./mcp-server.ts";
import { HTTPException } from "hono/http-exception";
import { FilterError, normalizeFilters, parseList, parseSelection } from "./filters.ts";
import { notFound, techniqueView } from "./retrieval.ts";
import type { CatalogStore, StaticAssetProvider } from "./store.ts";

const AnyObjectSchema = z.record(z.string(), z.any());
const ErrorSchema = z.object({ error: z.string() });

export function createApp(db: CatalogStore, assets: StaticAssetProvider) {
  const app = new OpenAPIHono();

  app.use("/api/*", cors());
  app.use("/api/*", async (c, next) => {
    await next();
    if (c.req.method === "GET" && c.res.status === 200 && !c.res.headers.has("Cache-Control")) {
      c.res.headers.set("Cache-Control", "public, max-age=300, s-maxage=3600");
    }
  });
  app.use("/mcp", cors());
  app.use("/AGENTS.md", cors());
  app.use("/llms.txt", cors());

  // --- Remote Streamable HTTP MCP Endpoint ---
  app.all("/mcp", (c) => handleMcpHttpRequest(db, c.req.raw, assets));

  // --- Static Agent Fast-Paths ---
  app.get("/AGENTS.md", (c) => {
    const content = assets.getAgentsMd();
    if (content === null) return c.text("AGENTS.md not available", 503);
    return c.text(content, 200, { "Content-Type": "text/markdown; charset=utf-8" });
  });

  app.get("/llms.txt", (c) => {
    const content = assets.getLlmsTxt();
    if (content === null) return c.text("Run npm run build first.", 503);
    return c.text(content, 200, { "Content-Type": "text/plain; charset=utf-8" });
  });

  app.get("/api/v1/manifest.json", (c) => {
    const content = assets.getManifestJson();
    if (content === null) return c.json({ error: "manifest not built" }, 503);
    return c.text(content, 200, { "Content-Type": "application/json; charset=utf-8" });
  });

  app.get("/api/v1/index.jsonl", (c) => {
    const content = assets.getIndexJsonl();
    if (content === null) return c.text("", 503);
    return c.text(content, 200, { "Content-Type": "application/x-ndjson; charset=utf-8" });
  });

  app.get("/api/v1/graph.json", (c) => {
    const content = assets.getGraphJson();
    if (content === null) return c.json({ error: "graph not built" }, 503);
    return c.text(content, 200, { "Content-Type": "application/json; charset=utf-8" });
  });

  // --- OpenAPI Routes ---
  function filters(input: Parameters<typeof normalizeFilters>[0]) {
    try {
      return normalizeFilters(input, db.taxonomy);
    } catch (error) {
      if (!(error instanceof FilterError)) throw error;
      throw new HTTPException(400, { res: Response.json({ error: error.message }, { status: 400 }) });
    }
  }
  const backend = z.string().optional().openapi({ description: "Hardware backend ID or accelerator name", example: "H100" });
  const step_overhead = z.string().optional().openapi({ description: "Per-step cost from the manifest", example: "low" });
  const list = z.union([z.string(), z.array(z.string()).min(1)]).openapi({ description: "Comma-separated or repeated values" });
  const selection = list.transform(parseSelection).optional();
  const invalidFilters = { description: "Invalid filters", content: { "application/json": { schema: ErrorSchema } } };

  const searchRoute = createRoute({
    method: "get",
    path: "/api/v1/techniques",
    tags: ["Techniques"],
    summary: "Search and filter pre-training techniques",
    description:
      "Ranked full-text search combined with multi-facet filters (category, modality, scale regime, optimization axis, evidence tier, scaling verdict, blast radius, symptom, era range).",
    request: {
      query: z.object({
        q: z.string().optional().openapi({ description: "Full-text search query", example: "logit explosion" }),
        backend,
        step_overhead,
        category: z.string().optional().openapi({ example: "attention-mechanisms" }),
        modality: z.string().optional().openapi({ example: "text" }),
        scale: z.string().optional().openapi({ description: "Scale regime id", example: "frontier" }),
        axis: z.string().optional().openapi({ description: "Optimization axis id", example: "stability" }),
        tier: z.string().optional().openapi({ description: "Evidence tier id", example: "T1_replicated_ablation" }),
        verdict: z.string().optional().openapi({ description: "Scaling verdict id", example: "scales-up" }),
        blast_radius: z.string().optional().openapi({ example: "local-module" }),
        symptom: z.string().optional().openapi({ example: "loss-spike" }),
        era_min: z.coerce.number().int().optional(),
        era_max: z.coerce.number().int().optional(),
        sort: z.enum(["relevance", "newest", "oldest", "tier", "name"]).optional(),
        limit: z.coerce.number().int().min(1).max(1000).optional(),
        offset: z.coerce.number().int().min(0).optional(),
      }),
    },
    responses: {
      400: invalidFilters,
      200: {
        description: "Matching technique cards",
        content: {
          "application/json": {
            schema: z.object({
              resolved_aliases: z.record(z.string()).optional(),
              total: z.number().int(),
              items: z.array(AnyObjectSchema),
            }),
          },
        },
      },
    },
  });

  app.openapi(searchRoute, (c) => {
    const { applied_filters, ...info } = filters(c.req.valid("query"));
    return c.json({ ...db.searchTechniques(applied_filters), ...info }, 200);
  });

  const recommendRoute = createRoute({
    method: "get",
    path: "/api/v1/recommend",
    tags: ["Techniques"],
    summary: "Recommend a conflict-free stack and report any missing prerequisites",
    request: {
      query: z.object({
        backend,
        step_overhead,
        blast_radius: selection,
        exclude_blast_radius: selection,
        category: selection,
        exclude_categories: selection,
        exclude_ids: selection.openapi({ description: "Technique IDs to skip, comma-separated or repeated" }),
        diverse_categories: z.enum(["true", "false", "1", "0"]).transform(v => v === "true" || v === "1").optional()
          .openapi({ description: "Prefer distinct primary categories before filling remaining slots" }),
        budget_mode: z.string().optional().openapi({ description: "balanced (default), wall-clock (also fixed-wallclock) or isoflop" }),
        scale: z.string().optional(),
        modality: z.string().optional(),
        axis: z.string().optional(),
        symptom: z.string().optional(),
        limit: z.coerce.number().int().min(1).max(25).optional(),
      }),
    },
    responses: {
      400: invalidFilters,
      200: {
        description: "Setup, ranked recommendations, stack check and skipped conflicts",
        content: { "application/json": { schema: AnyObjectSchema } },
      },
    },
  });
  app.openapi(recommendRoute, c => {
    const { applied_filters, ...info } = filters(c.req.valid("query"));
    return c.json({ ...db.recommendForSetup(applied_filters), ...info }, 200);
  });

  const getTechRoute = createRoute({
    method: "get",
    path: "/api/v1/techniques/{id}",
    tags: ["Techniques"],
    summary: "Get a technique specification or selected Markdown sections",
    request: {
      query: z.object({
        compact: z.enum(["true", "false"]).optional(),
        sections: list.transform(parseList).pipe(z.array(z.string().min(1))).optional()
          .openapi({ example: "pseudocode,knobs,smoke_test" }),
      }),
      params: z.object({ id: z.string().openapi({ example: "qk-norm" }) }),
    },
    responses: {
      400: invalidFilters,
      200: {
        description: "Full technique metadata, Markdown body, bidirectional 1-hop edges, and recipes",
        content: { "application/json": { schema: AnyObjectSchema } },
      },
      404: {
        description: "Technique not found",
        content: { "application/json": { schema: ErrorSchema } },
      },
    },
  });

  app.openapi(getTechRoute, (c) => {
    const { id } = c.req.valid("param");
    const item = db.getTechnique(id);
    if (!item) return c.json({ error: notFound(db, "techniques", id) }, 404);
    const { compact, sections } = c.req.valid("query");
    return c.json(techniqueView(item, { compact: compact === "true", sections }), 200);
  });

  const checkStackRoute = createRoute({
    method: "get",
    path: "/api/v1/graph/check",
    tags: ["Lite-Graph"],
    summary: "Check a proposed technique stack for conflicts, missing prerequisites, synergies, scale and backend warnings",
    request: {
      query: z.object({
        backend,
        scale: z.string().optional().openapi({ description: "Warn about scale mismatches", example: "tiny-speedrun" }),
        ids: z.string().openapi({
          description: "Comma-separated list of technique IDs",
          example: "muon-optimizer,qk-norm,fp8-blockwise-training",
        }),
      }),
    },
    responses: {
      400: invalidFilters,
      200: {
        description: "Stack compatibility report",
        content: { "application/json": { schema: AnyObjectSchema } },
      },
    },
  });

  app.openapi(checkStackRoute, (c) => {
    const { ids, ...args } = c.req.valid("query");
    const selected = ids
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const { applied_filters, ...info } = filters(args);
    return c.json({ ...db.checkStack(selected, applied_filters.backend, applied_filters.scale), ...info }, 200);
  });

  const lineageRoute = createRoute({
    method: "get",
    path: "/api/v1/graph/lineage/{id}",
    tags: ["Lite-Graph"],
    summary: "Trace evolutionary lineage (ancestors & descendants via evolved_from edges)",
    request: {
      params: z.object({ id: z.string().openapi({ example: "qk-norm" }) }),
    },
    responses: {
      200: {
        description: "Lineage DAG",
        content: { "application/json": { schema: AnyObjectSchema } },
      },
      404: {
        description: "Technique not found",
        content: { "application/json": { schema: ErrorSchema } },
      },
    },
  });

  app.openapi(lineageRoute, (c) => {
    const { id } = c.req.valid("param");
    const lineage = db.traceLineage(id);
    if (!lineage) return c.json({ error: notFound(db, "techniques", id) }, 404);
    return c.json(lineage, 200);
  });

  const diagnoseRoute = createRoute({
    method: "get",
    path: "/api/v1/diagnose/{symptom}",
    tags: ["Diagnostics"],
    summary: "Diagnose a live training failure symptom and retrieve ranked interventions + playbooks",
    request: {
      params: z.object({ symptom: z.string().openapi({ example: "loss-spike" }) }),
      query: z.object({ scale: z.string().optional().openapi({ example: "large" }) }),
    },
    responses: {
      400: invalidFilters,
      200: {
        description: "Ranked interventions and playbooks",
        content: { "application/json": { schema: AnyObjectSchema } },
      },
    },
  });

  app.openapi(diagnoseRoute, (c) => {
    const { symptom } = c.req.valid("param");
    const { applied_filters, ...info } = filters(c.req.valid("query"));
    return c.json({ ...db.diagnoseSymptom(symptom, applied_filters.scale), ...info }, 200);
  });

  const listRecipesRoute = createRoute({
    method: "get",
    path: "/api/v1/recipes",
    tags: ["Recipes"],
    summary: "List composed end-to-end pre-training recipes",
    responses: {
      200: {
        description: "Recipes list",
        content: { "application/json": { schema: z.object({ items: z.array(AnyObjectSchema) }) } },
      },
    },
  });

  app.openapi(listRecipesRoute, (c) => {
    return c.json({ items: db.listRecipes() }, 200);
  });

  const diffRecipesRoute = createRoute({
    method: "get",
    path: "/api/v1/recipes/diff",
    tags: ["Recipes"],
    summary: "Diff two composed recipes to inspect shared techniques, deltas, and direct evolutionary leaps",
    request: {
      query: z.object({
        a: z.string().openapi({ example: "modded-nanogpt-speedrun" }),
        b: z.string().openapi({ example: "deepseek-v3-stack" }),
      }),
    },
    responses: {
      200: {
        description: "Recipe diff report",
        content: { "application/json": { schema: AnyObjectSchema } },
      },
      404: {
        description: "One or both recipes not found",
        content: { "application/json": { schema: ErrorSchema } },
      },
    },
  });

  app.openapi(diffRecipesRoute, (c) => {
    const { a, b } = c.req.valid("query");
    const diff = db.diffRecipes(a, b);
    if (!diff) return c.json({ error: `recipe "${a}" or "${b}" not found` }, 404);
    return c.json(diff, 200);
  });

  const getRecipeRoute = createRoute({
    method: "get",
    path: "/api/v1/recipes/{id}",
    tags: ["Recipes"],
    summary: "Get full composed recipe with automated lite-graph stack check",
    request: {
      params: z.object({ id: z.string().openapi({ example: "deepseek-v3-stack" }) }),
    },
    responses: {
      200: {
        description: "Full recipe",
        content: { "application/json": { schema: AnyObjectSchema } },
      },
      404: {
        description: "Recipe not found",
        content: { "application/json": { schema: ErrorSchema } },
      },
    },
  });

  app.openapi(getRecipeRoute, (c) => {
    const { id } = c.req.valid("param");
    const item = db.getRecipe(id);
    if (!item) return c.json({ error: notFound(db, "recipes", id) }, 404);
    return c.json(item, 200);
  });

  const listPlaybooksRoute = createRoute({
    method: "get",
    path: "/api/v1/playbooks",
    tags: ["Diagnostics"],
    summary: "List all diagnostic & hill-climbing playbooks",
    responses: {
      200: {
        description: "Playbooks",
        content: { "application/json": { schema: z.object({ items: z.array(AnyObjectSchema) }) } },
      },
    },
  });

  app.openapi(listPlaybooksRoute, (c) => c.json({ items: db.listPlaybooks() }, 200));

  const listOpenProblemsRoute = createRoute({
    method: "get",
    path: "/api/v1/open-problems",
    tags: ["Innovation"],
    summary: "List open pre-training problems, expired bottlenecks, and high-value hypotheses",
    responses: {
      200: {
        description: "Open problems",
        content: { "application/json": { schema: z.object({ items: z.array(AnyObjectSchema) }) } },
      },
    },
  });

  app.openapi(listOpenProblemsRoute, (c) => c.json({ items: db.listOpenProblems() }, 200));

  const listLabsRoute = createRoute({
    method: "get",
    path: "/api/v1/labs",
    tags: ["Labs"],
    summary: "List frontier lab pre-training dossiers, hardware fleets, interconnects, and signature techniques",
    request: {
      query: z.object({
        q: z.string().optional().openapi({ example: "RoCEv2" }),
        accelerator: z.string().optional().openapi({ example: "TPU" }),
        openness: z.string().optional().openapi({ example: "open-weights" }),
      }),
    },
    responses: {
      200: {
        description: "Frontier lab dossiers",
        content: { "application/json": { schema: z.object({ items: z.array(AnyObjectSchema) }) } },
      },
    },
  });

  app.openapi(listLabsRoute, (c) => {
    const query = c.req.valid("query");
    return c.json({ items: db.listLabs(query) }, 200);
  });

  const getLabRoute = createRoute({
    method: "get",
    path: "/api/v1/labs/{id}",
    tags: ["Labs"],
    summary: "Get full frontier lab pre-training dossier, hardware topology table, niche techniques, and sources",
    request: {
      params: z.object({ id: z.string().openapi({ example: "deepseek" }) }),
    },
    responses: {
      200: {
        description: "Full frontier lab dossier",
        content: { "application/json": { schema: AnyObjectSchema } },
      },
      404: {
        description: "Lab not found",
        content: { "application/json": { schema: ErrorSchema } },
      },
    },
  });

  app.openapi(getLabRoute, (c) => {
    const { id } = c.req.valid("param");
    const lab = db.getLab(id);
    if (!lab) return c.json({ error: notFound(db, "labs", id) }, 404);
    return c.json(lab, 200);
  });

  const listSourcesRoute = createRoute({
    method: "get",
    path: "/api/v1/sources",
    tags: ["Sources"],
    summary: "List canonicalized external papers, repos, PRs, and blogs",
    request: {
      query: z.object({ q: z.string().optional() }),
    },
    responses: {
      200: {
        description: "Sources",
        content: { "application/json": { schema: z.object({ items: z.array(AnyObjectSchema) }) } },
      },
    },
  });

  app.openapi(listSourcesRoute, (c) => {
    const { q } = c.req.valid("query");
    return c.json({ items: db.listSources(q) }, 200);
  });

  // --- OpenAPI 3.1 JSON + Scalar Docs ---
  app.doc("/api/v1/openapi.json", {
    openapi: "3.1.0",
    info: {
      title: "pretrain-index API",
      version: "0.7.0",
      description:
        "Read-only ranked full-text + lite-graph API and stateless Streamable HTTP MCP server (/mcp) for foundation model pre-training techniques across all eras, scales, and modalities.",
    },
    servers: [{ url: "/" }],
  });

  const scalarMiddleware = Scalar({
    url: "/api/v1/openapi.json",
    pageTitle: "pretrain-index · API Reference",
    theme: "default",
    defaultHttpClient: { targetKey: "shell", clientKey: "curl" },
  });

  const DOCS_HEADER_HTML = `
  <style>
    :root { --scalar-custom-header-height: 44px; }
    .pi-docs-bar {
      position: sticky;
      top: 0;
      z-index: 1000;
      height: 44px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      padding: 0 18px;
      border-bottom: 1px solid var(--scalar-border-color, rgba(128, 128, 128, 0.22));
      background: var(--scalar-background-1, #fafaf9);
      color: var(--scalar-color-1, #171717);
      font: 12px/1 ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      box-sizing: border-box;
    }
    .pi-docs-bar a {
      color: inherit;
      text-decoration: none;
      transition: color 0.15s;
    }
    .pi-docs-bar a:hover { color: #2b6ea6; }
    .pi-docs-home {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-weight: 700;
      letter-spacing: -0.3px;
    }
    .pi-docs-nav {
      display: flex;
      align-items: center;
      gap: 16px;
      color: var(--scalar-color-2, #68686d);
    }
    @media (max-width: 600px) {
      .pi-docs-nav a:not(:first-child) { display: none; }
    }
  </style>
  <header class="pi-docs-bar">
    <a class="pi-docs-home" href="/">← pretrain-index</a>
    <nav class="pi-docs-nav" aria-label="Docs navigation">
      <a href="/">Workbench</a>
      <a href="/AGENTS.md">AGENTS.md</a>
      <a href="/mcp">MCP</a>
      <a href="/api/v1/openapi.json">OpenAPI JSON</a>
    </nav>
  </header>
`;

  const docsHandler = async (c: Parameters<typeof scalarMiddleware>[0], next: Parameters<typeof scalarMiddleware>[1]) => {
    const res = await scalarMiddleware(c, next);
    if (!res) return;
    const html = await res.text();
    const withBar = html.replace("<body>", `<body>${DOCS_HEADER_HTML}`);
    return c.html(withBar, 200);
  };

  app.get("/docs", docsHandler);
  app.get("/docs/", docsHandler);

  // --- Static Vanilla Workbench UI ---
  // Mirror Pages collection snapshots when running the standalone Node or Worker app.
  app.get("/static/v1/techniques.json", c => c.json(db.searchTechniques({ limit: 1000 })));
  app.get("/static/v1/labs.json", c => c.json({ items: db.listLabs() }));
  app.get("/static/v1/sources.json", c => c.json({ items: db.listSources() }));

  const staticRoutes: Record<string, string> = {
    "/": "index.html",
    "/index.html": "index.html",
    "/styles.css": "styles.css",
    "/search-scoring.js": "search-scoring.js",
    "/static/v1/search-text.json": "search-text.json",
    "/app.js": "app.js",
    "/favicon.svg": "favicon.svg",
    "/og.png": "og.png",
  };

  for (const [routePath, filename] of Object.entries(staticRoutes)) {
    app.get(routePath, (c) => {
      const asset = assets.getWebAsset(filename);
      if (!asset) return c.text("UI asset not found", 404);
      const body = asset.content instanceof Uint8Array ? (asset.content as Uint8Array<ArrayBuffer>) : asset.content;
      return c.body(body, 200, { "Content-Type": asset.contentType });
    });
  }

  return app;
}
