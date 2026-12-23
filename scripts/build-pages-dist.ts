import { copyFileSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { createApp } from "../src/api.ts";
import { WORKER_BUNDLE_PATH } from "../src/build.ts";
import { createBundleAssetProvider, MemoryCatalogStore, type WorkerBundle } from "../src/memory-store.ts";
import { ROOT_DIR } from "../src/schema.ts";

async function main() {
  const workerJsPath = resolve(ROOT_DIR, ".cloudflare/output/v1/workers/default/bundle/index.js");
  if (!existsSync(workerJsPath)) {
    console.error(`Missing compiled worker bundle at ${workerJsPath}. Run 'npm run build:worker' first.`);
    process.exit(1);
  }
  if (!existsSync(WORKER_BUNDLE_PATH)) {
    console.error(`Missing worker data bundle at ${WORKER_BUNDLE_PATH}. Run 'npm run build' first.`);
    process.exit(1);
  }

  const distDir = resolve(ROOT_DIR, ".generated/pages-dist");
  rmSync(distDir, { recursive: true, force: true });
  mkdirSync(resolve(distDir, "api/v1/techniques"), { recursive: true });
  mkdirSync(resolve(distDir, "api/v1/labs"), { recursive: true });
  mkdirSync(resolve(distDir, "api/v1/graph/lineage"), { recursive: true });
  mkdirSync(resolve(distDir, "static/v1/techniques"), { recursive: true });
  mkdirSync(resolve(distDir, "static/v1/labs"), { recursive: true });
  mkdirSync(resolve(distDir, "docs"), { recursive: true });

  // 1. Copy Pages Functions Worker bundle
  copyFileSync(workerJsPath, resolve(distDir, "_worker.js"));

  // 2. Copy static web UI + root agent fast-path files (served free with 0 Worker invocations)
  const staticRootCopies: Array<[string, string]> = [
    ["web/index.html", "index.html"],
    ["web/styles.css", "styles.css"],
    ["web/app.js", "app.js"],
    [".generated/static/search-scoring.js", "search-scoring.js"],
    [".generated/static/search-text.json", "static/v1/search-text.json"],
    ["web/favicon.svg", "favicon.svg"],
    ["assets/social-preview.png", "og.png"],
    ["AGENTS.md", "AGENTS.md"],
    [".generated/static/llms.txt", "llms.txt"],
    [".generated/static/manifest.json", "api/v1/manifest.json"],
    [".generated/static/index.jsonl", "api/v1/index.jsonl"],
    [".generated/static/graph.json", "api/v1/graph.json"],
  ];
  for (const [src, dst] of staticRootCopies) {
    copyFileSync(resolve(ROOT_DIR, src), resolve(distDir, dst));
  }

  // Static robots.txt (keeps crawlers on static fast-paths, away from RPC/dynamic query routes)
  const robotsTxt = `User-agent: *
Allow: /
Disallow: /mcp
Disallow: /api/v1/recommend
Disallow: /api/v1/graph/check
Disallow: /api/v1/recipes/diff
`;
  writeFileSync(resolve(distDir, "robots.txt"), robotsTxt, "utf8");

  // Branded 404.html so Cloudflare Pages returns real HTTP 404 (not SPA 200 index.html) for unknown paths,
  // with zero Worker invocations for scanner/bot 404 probes.
  const notFoundHtml = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta name="color-scheme" content="light dark" />
  <title>404 · pretrain-index</title>
  <link rel="icon" href="/favicon.svg" type="image/svg+xml" />
  <link rel="stylesheet" href="/styles.css" />
</head>
<body style="display:grid;place-items:center;min-height:100vh;padding:24px">
  <main class="info-card" style="max-width:520px;width:100%">
    <div class="kicker rust">HTTP 404 · Not Found</div>
    <h1 style="margin:8px 0 10px;font-size:22px">Resource not found</h1>
    <p class="muted" style="margin:0 0 16px">The requested page or catalog ID does not exist in <code>pretrain-index</code>.</p>
    <p class="mono" style="margin:0;font-size:13px">
      <a class="blue" href="/">← Workbench</a> ·
      <a class="blue" href="/docs/">Scalar API Docs</a> ·
      <a class="blue" href="/api/v1/manifest.json">manifest.json</a>
    </p>
  </main>
</body>
</html>
`;
  writeFileSync(resolve(distDir, "404.html"), notFoundHtml, "utf8");

  // 3. Load MemoryCatalogStore + Hono app to materialize exact static JSON & HTML endpoints
  const bundle = JSON.parse(readFileSync(WORKER_BUNDLE_PATH, "utf8")) as WorkerBundle;
  const store = new MemoryCatalogStore(bundle);
  const assets = createBundleAssetProvider(bundle);
  const app = createApp(store, assets);

  // OpenAPI 3.1 JSON + Scalar interactive API docs HTML (0 Worker invocations + Pages Web Analytics!)
  const openApiRes = await app.request("/api/v1/openapi.json");
  if (!openApiRes.ok) {
    throw new Error(`Failed to generate openapi.json: HTTP ${openApiRes.status}`);
  }
  writeFileSync(resolve(distDir, "api/v1/openapi.json"), await openApiRes.text(), "utf8");

  const docsRes = await app.request("/docs/");
  if (!docsRes.ok) {
    throw new Error(`Failed to generate docs/index.html: HTTP ${docsRes.status}`);
  }
  writeFileSync(resolve(distDir, "docs/index.html"), await docsRes.text(), "utf8");

  // Parameterless API collection endpoints
  writeFileSync(resolve(distDir, "api/v1/recipes"), JSON.stringify({ items: store.listRecipes() }), "utf8");
  writeFileSync(resolve(distDir, "api/v1/playbooks"), JSON.stringify({ items: store.listPlaybooks() }), "utf8");
  writeFileSync(resolve(distDir, "api/v1/open-problems"), JSON.stringify({ items: store.listOpenProblems() }), "utf8");

  // Static JSON snapshots under /static/v1/* for zero-Worker Web UI browsing & search
  writeFileSync(
    resolve(distDir, "static/v1/techniques.json"),
    JSON.stringify(store.searchTechniques({ limit: 1000 })),
    "utf8",
  );
  writeFileSync(resolve(distDir, "static/v1/labs.json"), JSON.stringify({ items: store.listLabs() }), "utf8");
  writeFileSync(resolve(distDir, "static/v1/sources.json"), JSON.stringify({ items: store.listSources() }), "utf8");

  // Per-item static detail JSONs for both Web UI (/static/v1/*) AND direct REST API lookups (/api/v1/*)
  let techCount = 0;
  let lineageCount = 0;
  for (const t of bundle.techniques) {
    const detail = store.getTechnique(t.meta.id);
    if (detail) {
      const json = JSON.stringify(detail);
      writeFileSync(resolve(distDir, `static/v1/techniques/${t.meta.id}.json`), json, "utf8");
      writeFileSync(resolve(distDir, `api/v1/techniques/${t.meta.id}`), json, "utf8");
      techCount++;
    }
    const lineage = store.traceLineage(t.meta.id);
    if (lineage) {
      writeFileSync(resolve(distDir, `api/v1/graph/lineage/${t.meta.id}`), JSON.stringify(lineage), "utf8");
      lineageCount++;
    }
  }
  let labCount = 0;
  for (const l of bundle.labs) {
    const detail = store.getLab(l.meta.id);
    if (detail) {
      const json = JSON.stringify(detail);
      writeFileSync(resolve(distDir, `static/v1/labs/${l.meta.id}.json`), json, "utf8");
      writeFileSync(resolve(distDir, `api/v1/labs/${l.meta.id}`), json, "utf8");
      labCount++;
    }
  }
  // 4. Cloudflare Pages _routes.json — EXPLICIT ALLOWLIST of dynamic routes ONLY.
  // Every static file, detail lookup (/api/v1/techniques/:id, /labs/:id, /graph/lineage/:id),
  // /docs/, /robots.txt, and 100% of random 404/bot scanner probes bypass _worker.js completely (0 invocations).
  // Note: /api/v1/recipes stays a static file (0 Worker invocations), while /api/v1/recipes/* handles /recipes/diff & /recipes/:id.
  const routesConfig = {
    version: 1,
    include: [
      "/mcp",
      "/api/v1/techniques",
      "/api/v1/recommend",
      "/api/v1/labs",
      "/api/v1/sources",
      "/api/v1/graph/check",
      "/api/v1/diagnose/*",
      "/api/v1/recipes/*",
    ],
    exclude: ["/api/v1/recipes"],
  };
  writeFileSync(resolve(distDir, "_routes.json"), JSON.stringify(routesConfig, null, 2) + "\n", "utf8");

  // 5. Cloudflare Pages _headers — exact Content-Type, CORS, and edge caching on all static assets
  const headersContent = `/api/v1/manifest.json
  Content-Type: application/json; charset=utf-8
  Access-Control-Allow-Origin: *
  Cache-Control: public, max-age=300, s-maxage=3600

/api/v1/graph.json
  Content-Type: application/json; charset=utf-8
  Access-Control-Allow-Origin: *
  Cache-Control: public, max-age=300, s-maxage=3600

/api/v1/openapi.json
  Content-Type: application/json; charset=utf-8
  Access-Control-Allow-Origin: *
  Cache-Control: public, max-age=300, s-maxage=3600

/api/v1/index.jsonl
  Content-Type: application/x-ndjson; charset=utf-8
  Access-Control-Allow-Origin: *
  Cache-Control: public, max-age=300, s-maxage=3600

/api/v1/recipes
  Content-Type: application/json; charset=utf-8
  Access-Control-Allow-Origin: *
  Cache-Control: public, max-age=300, s-maxage=3600

/api/v1/recipes/*
  Content-Type: application/json; charset=utf-8
  Access-Control-Allow-Origin: *
  Cache-Control: public, max-age=300, s-maxage=3600

/api/v1/techniques/*
  Content-Type: application/json; charset=utf-8
  Access-Control-Allow-Origin: *
  Cache-Control: public, max-age=300, s-maxage=3600

/api/v1/labs/*
  Content-Type: application/json; charset=utf-8
  Access-Control-Allow-Origin: *
  Cache-Control: public, max-age=300, s-maxage=3600

/api/v1/graph/lineage/*
  Content-Type: application/json; charset=utf-8
  Access-Control-Allow-Origin: *
  Cache-Control: public, max-age=300, s-maxage=3600

/api/v1/playbooks
  Content-Type: application/json; charset=utf-8
  Access-Control-Allow-Origin: *
  Cache-Control: public, max-age=300, s-maxage=3600

/api/v1/open-problems
  Content-Type: application/json; charset=utf-8
  Access-Control-Allow-Origin: *
  Cache-Control: public, max-age=300, s-maxage=3600

/static/*
  Content-Type: application/json; charset=utf-8
  Access-Control-Allow-Origin: *
  Cache-Control: public, max-age=300, s-maxage=3600

/AGENTS.md
  Content-Type: text/markdown; charset=utf-8
  Access-Control-Allow-Origin: *
  Cache-Control: public, max-age=300, s-maxage=3600

/llms.txt
  Content-Type: text/plain; charset=utf-8
  Access-Control-Allow-Origin: *
  Cache-Control: public, max-age=300, s-maxage=3600

/robots.txt
  Content-Type: text/plain; charset=utf-8
  Cache-Control: public, max-age=3600, s-maxage=86400

/docs/*
  Cache-Control: public, max-age=300, s-maxage=3600

/styles.css
  Cache-Control: public, max-age=600, s-maxage=3600

/app.js
  Cache-Control: public, max-age=600, s-maxage=3600

/search-scoring.js
  Cache-Control: public, max-age=600, s-maxage=3600

/favicon.svg
  Cache-Control: public, max-age=86400, s-maxage=86400

/og.png
  Cache-Control: public, max-age=86400, s-maxage=86400
`;
  writeFileSync(resolve(distDir, "_headers"), headersContent, "utf8");

  console.log(
    `Built Cloudflare Pages static dist at ${distDir}: ${techCount} techniques, ${lineageCount} lineages, ${labCount} labs, static /docs/, and ${routesConfig.include.length} allowlisted Worker routes.`,
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
