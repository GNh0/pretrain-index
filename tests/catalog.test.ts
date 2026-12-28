import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { after, before, describe, it } from "node:test";
import { createApp } from "../src/api.ts";
import { buildCatalog, WORKER_BUNDLE_PATH } from "../src/build.ts";
import { CatalogDB } from "../src/db.ts";
import { createBundleAssetProvider, MemoryCatalogStore, type WorkerBundle } from "../src/memory-store.ts";
import { createNodeAssetProvider } from "../src/node-assets.ts";
import { resolveHardwareBackend, toCard } from "../src/search-scoring.ts";
import { sliceMarkdownSections } from "../src/markdown.ts";
import { validateCorpus } from "../src/parser.ts";
import { createSchemas, loadTaxonomy } from "../src/schema.ts";

function mcpClient(app: ReturnType<typeof createApp>) {
  return async function call(name: string, args: Record<string, unknown>, error?: RegExp) {
    const res = await app.request("/mcp", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json, text/event-stream" },
      body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/call", params: { name, arguments: args } }),
    });
    const { result } = await res.json() as { result: { isError?: boolean; content: { text: string }[] } };
    const text = result.content[0].text;
    assert.equal(Boolean(result.isError), Boolean(error), text.slice(0, 180));
    if (error) return assert.match(text, error);
    return JSON.parse(text);
  };
}

describe("pretrain-index corpus & engine", () => {
  let db: CatalogDB;
  let memStore: MemoryCatalogStore;
  let bundle: WorkerBundle;

  before(() => {
    buildCatalog();
    db = new CatalogDB();
    bundle = JSON.parse(readFileSync(WORKER_BUNDLE_PATH, "utf8")) as WorkerBundle;
    memStore = new MemoryCatalogStore(bundle);
  });

  after(() => {
    db.close();
  });

  it("validates entire corpus with 0 errors, 0 warnings, 27/27 categories, and 0 isolated graph nodes", () => {
    const taxonomy = loadTaxonomy();
    const { corpus, errors, warnings } = validateCorpus();
    assert.equal(errors.length, 0, `validation errors: ${JSON.stringify(errors)}`);
    assert.equal(warnings.length, 0, `validation warnings: ${JSON.stringify(warnings)}`);
    assert.ok(corpus.techniques.length >= 331);
    assert.ok(corpus.recipes.length >= 30);
    assert.ok(corpus.playbooks.length >= 14);
    assert.ok(corpus.openProblems.length >= 17);
    assert.ok(corpus.labs.length >= 24);
    assert.ok(corpus.labDocs.length >= 6);

    const populatedCats = new Set(corpus.techniques.map((t) => t.meta.category));
    for (const c of taxonomy.categories) {
      assert.ok(populatedCats.has(c.id), `category ${c.id} must have at least one technique`);
    }

    const degree = new Map<string, number>();
    for (const t of corpus.techniques) degree.set(t.meta.id, 0);
    for (const e of bundle.edges) {
      degree.set(e.src, (degree.get(e.src) ?? 0) + 1);
      degree.set(e.dst, (degree.get(e.dst) ?? 0) + 1);
    }
    const isolated = [...degree.entries()].filter(([, d]) => d === 0).map(([id]) => id);
    assert.deepEqual(isolated, [], "no technique should be isolated in the lite-graph");

    // Strict lite-graph chronology, conflict symmetry, transitive consistency, and alias uniqueness
    const techById = new Map(corpus.techniques.map((t) => [t.meta.id, t.meta]));
    const revEvolved = bundle.edges.filter(
      (e) => e.rel === "evolved_from" && (techById.get(e.src)?.era ?? 0) < (techById.get(e.dst)?.era ?? 0),
    );
    assert.deepEqual(revEvolved, [], "evolved_from edges must not point forward in era");

    const revRequires = bundle.edges.filter(
      (e) => e.rel === "requires" && (techById.get(e.src)?.era ?? 0) < (techById.get(e.dst)?.era ?? 0),
    );
    assert.deepEqual(revRequires, [], "requires edges must not point forward in era");

    const confDirected = new Set(bundle.edges.filter((e) => e.rel === "conflicts_with").map((e) => `${e.src}|${e.dst}`));
    const asymConflicts = bundle.edges.filter((e) => e.rel === "conflicts_with" && !confDirected.has(`${e.dst}|${e.src}`));
    assert.deepEqual(asymConflicts, [], "conflicts_with edges must be symmetric");

    const reqMap = new Map<string, string[]>();
    for (const e of bundle.edges) {
      if (e.rel === "requires") {
        const list = reqMap.get(e.src) ?? [];
        list.push(e.dst);
        reqMap.set(e.src, list);
      }
    }
    const transitiveContradictions: string[] = [];
    for (const id of techById.keys()) {
      const closure = new Set([id]);
      const queue = [id];
      while (queue.length > 0) {
        const cur = queue.shift()!;
        for (const nxt of reqMap.get(cur) ?? []) {
          if (!closure.has(nxt)) {
            closure.add(nxt);
            queue.push(nxt);
          }
        }
      }
      const arr = [...closure];
      for (let i = 0; i < arr.length; i++) {
        for (let j = i + 1; j < arr.length; j++) {
          if (confDirected.has(`${arr[i]}|${arr[j]}`)) {
            transitiveContradictions.push(`${id}: (${arr[i]}, ${arr[j]})`);
          }
        }
      }
    }
    assert.deepEqual(transitiveContradictions, [], "transitive requires closure must never self-conflict");

    const aliasOwners = new Map<string, string[]>();
    for (const t of corpus.techniques) {
      for (const a of t.meta.aliases ?? []) {
        const key = a.toLowerCase().trim();
        const owners = aliasOwners.get(key) ?? [];
        owners.push(t.meta.id);
        aliasOwners.set(key, owners);
      }
    }
    const collidingAliases = [...aliasOwners.entries()].filter(([, ids]) => ids.length > 1);
    assert.deepEqual(collidingAliases, [], "technique aliases must be unique across the corpus");

    // 100% source provenance & observation coverage
    for (const t of corpus.techniques) {
      assert.ok(t.meta.sources.length >= 1, `${t.meta.id} must cite at least one primary source`);
      assert.ok(t.meta.observations.length >= 1, `${t.meta.id} must record at least one cited observation`);
    }
    const dbSources = db.listSources() as Array<{ url: string; technique_ids: string[] }>;
    const memSources = memStore.listSources() as Array<{ url: string; technique_ids: string[] }>;
    assert.ok(dbSources.length >= 177, `expected all canonical sources (>=177), got ${dbSources.length}`);
    assert.equal(memSources.length, dbSources.length, "SQLite and MemoryCatalogStore source counts must match");
  });

  it("matches manifest category counts to search totals including secondary categories", () => {
    const { category_counts } = JSON.parse(bundle.staticAssets.manifestJson);
    for (const { id } of db.taxonomy.categories) {
      assert.equal(category_counts[id], db.searchTechniques({ category: id }).total, id);
    }
  });

  it("validates backend IDs, defaults portable entries and exports tags consistently", () => {
    const { TechniqueFrontmatterSchema: schema } = createSchemas();
    const meta = bundle.techniques[0].meta;
    assert.deepEqual(schema.parse({ ...meta, hardware_backends: undefined }).hardware_backends, ["hardware-agnostic"]);
    for (const hardware_backends of [[], ["cuda-invalid"]]) {
      assert.equal(schema.safeParse({ ...meta, hardware_backends }).success, false);
    }
    const assets = bundle.staticAssets;
    assert.deepEqual(JSON.parse(assets.manifestJson).taxonomy.hardware_backends, loadTaxonomy().hardware_backends);
    const tags = new Map(bundle.techniques.map(t => [t.meta.id, t.meta.hardware_backends]));
    for (const line of assets.indexJsonl.trim().split("\n")) {
      const row = JSON.parse(line);
      assert.deepEqual(row.hardware_backends, tags.get(row.id));
    }
    for (const id of ["qk-norm", "fp8-blockwise-training", "muon-optimizer"]) {
      assert.deepEqual(db.getTechnique(id)?.hardware_backends, tags.get(id));
      assert.deepEqual(memStore.getTechnique(id)?.hardware_backends, tags.get(id));
    }
  });

  it("publishes sparse outcome counts across stores, JSONL and compact MCP cards", async () => {
    const expected = { positive: 2, mixed: 1 };
    const id = "wsd-schedule";
    const meta = db.getTechnique(id)!;
    assert.equal(meta.observations.at(-1)?.outcome, "mixed");
    assert.match(meta.observations.at(-1)!.source_url, /v0\.7\.0\/v070-mixed-dev-results\.csv$/);
    assert.ok(!("observation_outcomes" in toCard({ ...meta, observations: [] })));
    const rows = bundle.staticAssets.indexJsonl.trim().split("\n").map(line => JSON.parse(line));
    for (const store of [db, memStore]) {
      const cards = store.searchTechniques({ limit: 1000 }).items;
      const byId = new Map(cards.map(t => [t.id, t]));
      assert.equal(rows.length, cards.length);
      for (const row of rows) {
        const card = byId.get(row.id)!;
        assert.deepEqual(row.observation_outcomes, card.observation_outcomes);
        const counts = Object.values(card.observation_outcomes ?? {});
        assert.ok(counts.every(n => n > 0));
        assert.equal(counts.reduce((a, b) => a + b, 0), card.observation_count);
      }
      assert.deepEqual(byId.get(id)?.observation_outcomes, expected);
      const call = mcpClient(createApp(store, createBundleAssetProvider(bundle)));
      const search = await call("search_techniques", { q: id, compact: true, limit: 1 });
      const rec = await call("recommend_for_setup", { category: "schedules-batching", compact: true, limit: 25 });
      for (const card of [search.items[0], rec.recommendations.find(t => t.id === id)]) {
        assert.equal(card.id, id);
        assert.deepEqual(card.observation_outcomes, expected);
        assert.ok(!("edges" in card));
      }
    }
  });

  it("resolves accelerator names without guessing unknown backends", () => {
    for (const { id } of loadTaxonomy().hardware_backends) {
      assert.deepEqual(resolveHardwareBackend(id), { id });
    }
    for (const [raw, id] of [
      ["L4", "cuda-ampere-ada"], ["H100", "cuda-hopper-blackwell"], ["M3", "apple-mlx"],
      ["NVL72", "cuda-multi-node"], ["V5P", "tpu"], ["MI355X", "amd-rocm"],
      ["Trn2", "aws-trainium"], ["any", "hardware-agnostic"],
    ]) {
      assert.deepEqual(resolveHardwareBackend(raw), { id, resolvedFrom: raw });
    }
    for (const raw of ["banana-gpu", "H1000", "", undefined]) assert.equal(resolveHardwareBackend(raw), null);
  });

  it("validates optional step cost and softly penalizes either throughput signal only for wall-clock", async () => {
    const { TechniqueFrontmatterSchema: schema } = createSchemas();
    const base = bundle.techniques[0];
    const costs = ["zero", "low", "moderate", "high-unless-fused"];
    assert.deepEqual(JSON.parse(bundle.staticAssets.manifestJson).taxonomy.step_overhead.map(t => t.id), costs);
    assert.equal(schema.safeParse({ ...base.meta, step_overhead: "fast" }).success, false);
    for (const cost of costs) assert.equal(schema.parse({ ...base.meta, step_overhead: cost }).step_overhead, cost);
    const techniques = ["a-heavy", "b-throughput", "c-light", "d-unknown"].map((id, i) => ({
      ...base,
      meta: schema.parse({
        ...base.meta, id, name: id, step_overhead: [costs[3], costs[2], costs[1], undefined][i],
        trades_off: i === 1 ? ["systems-throughput"] : [], edges: {},
      }),
    }));
    const store = new MemoryCatalogStore({ ...bundle, techniques, edges: [] });
    const ranking = (budget_mode?: "balanced" | "wall-clock" | "isoflop") =>
      store.recommendForSetup({ budget_mode }).stack_check.checked_ids;
    assert.deepEqual(ranking(), techniques.map(t => t.meta.id));
    assert.deepEqual(ranking("isoflop"), ranking("balanced"));
    assert.deepEqual(ranking("wall-clock"), ["c-light", "d-unknown", "a-heavy", "b-throughput"]);
    assert.equal(store.getTechnique("c-light")?.step_overhead, "low");
    assert.equal(store.searchTechniques({ step_overhead: "zero" }).total, 0);
    const app = createApp(store, createBundleAssetProvider(bundle));
    const call = mcpClient(app);
    for (const [name, route, key] of [
      ["search_techniques", "techniques", "items"], ["recommend_for_setup", "recommend", "recommendations"],
    ]) {
      const response = await app.request("/api/v1/" + route + "?step_overhead=low");
      const cards = (await response.json())[key];
      assert.deepEqual(cards.map(t => t.id), ["c-light"]);
      const [card] = (await call(name, { compact: true, step_overhead: "low" }))[key];
      for (const field of ["id", "optimizes", "trades_off", "blast_radius", "step_overhead"]) {
        assert.deepEqual(card[field], cards[0][field]);
      }
      const unknown = (await call(name, { compact: true }))[key].find(t => t.id === "d-unknown");
      assert.ok(!("step_overhead" in unknown));
      await call(name, { step_overhead: "fast" }, /Unknown step_overhead/);
    }
  });

  it("matches every backend against the entire catalog including CUDA inheritance", () => {
    const ampere = "cuda-ampere-ada", hopper = "cuda-hopper-blackwell", cluster = "cuda-multi-node";
    const portable = "hardware-agnostic";
    const expected = {
      [portable]: [], [ampere]: [ampere], [hopper]: [ampere, hopper], [cluster]: [ampere, hopper, cluster],
      tpu: ["tpu"], "amd-rocm": ["amd-rocm"], "apple-mlx": ["apple-mlx"], "aws-trainium": ["aws-trainium"],
    };
    assert.deepEqual(loadTaxonomy().hardware_backends.map(t => t.id).sort(), Object.keys(expected).sort());
    const all = db.searchTechniques({ limit: 1000 }).items;
    const ids = new Map<string, Set<string>>();
    for (const [backend, allowed] of Object.entries(expected)) {
      const params = { backend, limit: 1000 };
      const result = db.searchTechniques(params);
      assert.deepEqual(result, memStore.searchTechniques(params));
      assert.deepEqual(result.items, all.filter(t => t.hardware_backends.some(b => b === portable || allowed.includes(b))));
      assert.equal(result.total, result.items.length);
      const available = new Set(result.items.map(t => t.id));
      for (const t of result.items) {
        for (const id of t.edges.requires) {
          assert.ok(available.has(id), t.id + " requires " + id + " on " + backend);
        }
      }
      ids.set(backend, available);
    }
    for (const id of ["fp8-blockwise-training", "nvfp4-fp4-pretraining", "flash-attention-4-blackwell", "expert-parallelism-deepep"]) {
      assert.ok(ids.get(hopper)?.has(id));
      assert.ok(!ids.get("apple-mlx")?.has(id));
      assert.ok(!ids.get(ampere)?.has(id));
    }
    for (const id of ["muon-optimizer", "polar-express-and-normuon", "value-residual-learning", "qk-norm",
      "pre-ln-rmsnorm", "swiglu-and-gated-ffns", "wsd-schedule", "adamw-decoupled"]) {
      assert.ok(ids.get(portable)?.has(id), id);
    }
    assert.ok(ids.get(hopper)?.has("cuda-graphs-and-expandable-segments"));
    assert.ok(!ids.get(hopper)?.has("pipeline-parallelism-zero-bubble-dualpipe"));
    assert.ok(ids.get(cluster)?.has("pipeline-parallelism-zero-bubble-dualpipe"));
    assert.ok(ids.get("amd-rocm")?.has("expert-coupling-correlated-placement"));
    assert.ok(ids.get("tpu")?.has("slice-granularity-elastic-training"));
    assert.ok(ids.get("aws-trainium")?.has("triton-tile-compiler-kernel-codesign"));
  });

  it("warns once per incompatible stack member and separates unknown IDs", () => {
    const ids = ["muon-optimizer", "fp8-blockwise-training", "unknown", " fp8-blockwise-training ", "cuda-graphs-and-expandable-segments"];
    for (const store of [db, memStore]) {
      const report = store.checkStack(ids, "apple-mlx");
      assert.deepEqual(report, db.checkStack(ids, "apple-mlx"));
      assert.deepEqual(report.unknown_ids, ["unknown"]);
      assert.deepEqual(report.backend_warnings.map(w => w.id), [ids[1], ids[4]]);
      assert.deepEqual(report.backend_warnings[0].required_backends, ["cuda-hopper-blackwell"]);
      assert.ok(report.backend_warnings.every(w => w.requested_backend === "apple-mlx" && w.reason.includes(w.id)));
      assert.deepEqual(store.checkStack(ids).backend_warnings, []);
      assert.deepEqual(store.checkStack(ids, "cuda-hopper-blackwell").backend_warnings, []);
      assert.deepEqual(store.checkStack([], "apple-mlx").backend_warnings, []);
    }
  });

  it("ranks aliases, phrases, substrings and relaxed queries identically, including the browser module", async () => {
    const source = readFileSync("src/search-scoring.ts", "utf8");
    assert.doesNotMatch(source, /^\s*import\s+(?!type\b)|\b(?:require|import)\s*\(/m);
    assert.doesNotMatch(bundle.staticAssets.web["search-scoring.js"].content, /\bnode:|^\s*import\b/m);
    const { TechniqueIndex, toCard: browserCard } = await import("../.generated/static/search-scoring.js");
    assert.deepEqual(browserCard(db.getTechnique("wsd-schedule")!).observation_outcomes, { positive: 2, mixed: 1 });
    const extra = JSON.parse(readFileSync(".generated/static/search-text.json", "utf8"));
    const browser = new TechniqueIndex(memStore.searchTechniques({ limit: 1000 }).items, (id: string) => extra[id]);
    const setup = { diverse_categories: true, exclude_ids: ["wsd-schedule"], scale: "tiny-speedrun" };
    assert.deepEqual(browser.recommendForSetup(setup), db.recommendForSetup(setup));
    for (const [q, first] of [
      ["muon optimizer short training", "muon-optimizer"],
      ["untied embeddings head", "embedding-untie-and-sparse-row-updates"],
      ["Muon optimizer small language model pretraining", "muon-optimizer"],
      ["Muon orthogonal momentum optimizer speedrun", "muon-optimizer"],
      ["small scale byte-level language model pretraining efficiency", "byte-latent-and-dynamic-patching"],
      ["protein language model pretraining", "protein-language-model-pretraining-esm"],
      ["how to train a small language model with grouped query attention", "grouped-query-attention"],
      ["attention for long context language models", "rope-and-long-context-scaling-laws"],
    ]) {
      const result = db.searchTechniques({ q });
      assert.equal(result.items[0]?.id, first, q);
      assert.deepEqual(memStore.searchTechniques({ q }), result, q);
      assert.deepEqual(browser.searchTechniques({ q }), result, q);
    }
    const strictScale = db.searchTechniques({ q: "large scale byte-level model efficiency", scale: "tiny-speedrun" });
    assert.ok(strictScale.total > 0 && strictScale.items.every(t => t.scale_regimes.includes("tiny-speedrun")));
    assert.ok(db.searchTechniques({ q: "language model pretraining" }).items[0].modalities.includes("text"));
    for (const [q, id] of [
      ["mla", "multi-head-latent-attention"], ["multi head latent attention", "multi-head-latent-attention"],
      ["fp4", "nvfp4-fp4-pretraining"], ["bpb", "bpb-and-scaling-ladder-evals"],
      ["bits per byte", "bpb-and-scaling-ladder-evals"], ["apple silicon", "muon-optimizer"],
      ["deepep-all-to-all", "expert-parallelism-deepep"], ["nvfp4-mxfp4-training", "nvfp4-fp4-pretraining"],
      ["fa4", "flash-attention-4-blackwell"], ["qknorm", "qk-norm"],
      ["muon optimizer apple silicon", "muon-optimizer"], ["muon optimizer apple silicon absentxyz", "muon-optimizer"],
    ]) {
      const params = { q, limit: 1000 };
      const result = db.searchTechniques(params);
      assert.deepEqual(memStore.searchTechniques(params), result, q);
      assert.deepEqual(browser.searchTechniques(params), result, q);
      assert.ok(result.items.slice(0, 5).some(t => t.id === id), q);
    }
    const mlx = db.searchTechniques({ q: "apple silicon" }).items;
    assert.ok(mlx.every(t => t.hardware_backends.includes("apple-mlx")));
    const strict = db.searchTechniques({ q: "muon optimizer apple silicon" });
    const relaxed = db.searchTechniques({ q: "muon optimizer apple silicon absentxyz" });
    assert.equal(relaxed.total, strict.total, "an unmatched word must not change candidate membership");
    assert.ok(strict.items.some(t => !t.hardware_backends.includes("apple-mlx")), "partial matches survive");
    assert.equal(relaxed.items[0].id, "muon-optimizer");
    assert.equal(db.searchTechniques({ q: "absentxyz" }).total, 0);
    const muon = db.searchTechniques({ q: "muon" }).items;
    assert.ok(muon.some(t => t.id.includes("normuon")));
    assert.ok(muon.some(t => t.id.includes("meqmuon")));
    for (const sort of ["name", "newest", "oldest", "tier", "relevance"] as const) {
      const params = { q: "fp8 absentxyz", backend: "apple-mlx", sort, offset: 2, limit: 5 };
      assert.deepEqual(db.searchTechniques(params), memStore.searchTechniques(params));
      assert.deepEqual(browser.searchTechniques(params), db.searchTechniques(params));
    }
  });

  it("retains strong partial matches, normalizes inflections and keeps quantities in context", () => {
    const base = bundle.techniques[0];
    const techniques = ["aurora", "other"].map((id, i) => ({
      ...base, body: i ? "aurora spectral correction" : "",
      meta: { ...base.meta, id, name: id, aliases: [] },
    }));
    const store = new MemoryCatalogStore({ ...bundle, techniques, edges: [] });
    assert.deepEqual(store.searchTechniques({ q: "aurora spectral correction" }).items.map(t => t.id), ["aurora", "other"]);
    for (const [a, b] of [
      ["untied", "untie"], ["embeddings", "embedding"], ["optimizers", "optimizer"], ["schedules", "schedule"],
      ["layers", "layer"], ["heads", "head"], ["kernels", "kernel"], ["residuals", "residual"], ["tokens", "token"],
      ["norms", "norm"], ["weights", "weight"], ["gradients", "gradient"], ["clipped", "clip"], ["fused", "fuse"],
      ["quantized", "quantize"], ["averaged", "average"], ["averaging", "average"],
    ]) {
      const result = db.searchTechniques({ q: a });
      assert.ok(result.total, a);
      assert.deepEqual(result, db.searchTechniques({ q: b }), a);
    }
    const rotary = db.searchTechniques({ q: "rotary rope embeddings", limit: 2 });
    assert.ok(rotary.items.some(t => t.id === "rope-and-context-extension"));
    const q = "small scale byte-level language model fast convergence 12M parameters short budget";
    const result = db.searchTechniques({ q, limit: 3 });
    assert.deepEqual(result, memStore.searchTechniques({ q, limit: 3 }));
    assert.equal(result.items.length, 3);
    assert.ok(result.items.every(t => t.modalities.includes("text") && !["audio-speech", "diffusion-flow-matching"].includes(t.category)));
  });

  it("uses scale phrases as soft preferences and explicit scales as hard constraints", () => {
    const techniques = ["tiny-speedrun", "large"].map((scale, i) => ({
      ...bundle.techniques[0],
      meta: { ...bundle.techniques[0].meta, id: `filter-probe-${i}`, name: "Filter probe", scale_regimes: [scale] },
    }));
    const store = new MemoryCatalogStore({ ...bundle, techniques, edges: [] });
    const small = store.searchTechniques({ q: "small scale filter-probe" });
    const large = store.searchTechniques({ q: "large-scale filter-probe" });
    assert.deepEqual(small.items.map(t => t.id), ["filter-probe-0", "filter-probe-1"]);
    assert.deepEqual(large.items.map(t => t.id), ["filter-probe-1", "filter-probe-0"]);
    assert.deepEqual(store.searchTechniques({ q: "small scale filter-probe", scale: "large" }).items, large.items.slice(0, 1));
  });

  it("diversifies by accepted primary categories and rechecks deferred conflicts in rank order", () => {
    const base = bundle.techniques[0];
    const techniques = ["a", "b", "c", "d", "e", "f"].map((id, i) => ({
      ...base,
      meta: {
        ...base.meta, id, name: id, category: i < 3 || i === 5 ? "optimizers" : "schedules-batching",
        secondary_categories: ["optimizers", "schedules-batching"],
        edges: { ...base.meta.edges, conflicts_with: id === "d" ? ["a"] : id === "e" ? ["b"] : [] },
      },
    }));
    const store = new MemoryCatalogStore({ ...bundle, techniques, edges: [] });
    const ranked = (diverse_categories?: boolean, exclude_ids?: string | string[]) =>
      store.recommendForSetup({ limit: 3, diverse_categories, exclude_ids });
    assert.deepEqual(ranked().stack_check.checked_ids, ["a", "b", "c"]);
    assert.deepEqual(ranked(false).recommendations, ranked().recommendations);
    const result = ranked(true);
    assert.deepEqual(result.stack_check.checked_ids, ["a", "e", "c"]);
    assert.deepEqual(result.skipped_conflicts, [{ id: "d", conflicts_with: ["a"] }, { id: "b", conflicts_with: ["e"] }]);
    assert.deepEqual(result.stack_check.conflicts, []);
    assert.deepEqual(ranked(true, "a").stack_check.checked_ids, ["b", "d", "c"]);
    assert.deepEqual(ranked(true, ["a", "b"]).stack_check.checked_ids, ["c", "d", "e"]);
  });

  it("penalizes scale mismatches, skips conflicts and fills remaining slots", () => {
    const entries = ["tiny", "large", "both", "other"].map((id, i) => ({
      ...bundle.techniques[0],
      meta: {
        ...bundle.techniques[0].meta, id, name: id, scale_regimes: ["tiny-speedrun", "large", "frontier"],
        evidence_tier: i < 2 ? "T1_replicated_ablation" : "T2_single_ablation",
        scaling_verdict: ["small-scale-only", "large-scale-only", "scales-up", "regime-dependent"][i],
        edges: { requires: [], synergizes_with: [], evolved_from: [], conflicts_with: i === 0 ? ["both"] : i === 2 ? ["large"] : [] },
      },
    }));
    const store = new MemoryCatalogStore({ ...bundle, techniques: entries, edges: [] });
    for (const scale of ["tiny-speedrun", "large", "frontier"]) {
      const first = scale === "tiny-speedrun" ? "tiny" : "large";
      const r = store.recommendForSetup({ scale, limit: 2 });
      assert.deepEqual(r.stack_check.checked_ids, [first, "other"]);
      assert.deepEqual(r.skipped_conflicts, [{ id: "both", conflicts_with: [first] }]);
      assert.deepEqual(r.stack_check.conflicts, []);
    }
    assert.equal(db.recommendForSetup({ limit: 100 }).recommendations.length, 25);
    assert.equal(db.recommendForSetup({}).recommendations.length, 10);
    assert.deepEqual(db.recommendForSetup({ scale: "unknown" }).recommendations, []);
    const filters = { modality: "text", backend: "apple-mlx", scale: "large", axis: "stability", symptom: "loss-spike" };
    const result = db.recommendForSetup(filters);
    assert.ok(result.recommendations.length);
    assert.deepEqual(result, memStore.recommendForSetup(filters));
    assert.ok(result.recommendations.every(t => t.optimizes.includes("stability") && t.symptoms_addressed.includes("loss-spike")));
  });

  it("returns identical CLI, HTTP and MCP search, warning and setup reports", async () => {
    const backend = "apple-mlx";
    const ids = ["muon-optimizer", "fp8-blockwise-training"];
    const setup = { backend, scale: "tiny-speedrun", modality: "text" };
    const report = db.recommendForSetup(setup);
    assert.equal(report.recommendations.length, 10);
    assert.deepEqual(report.stack_check.conflicts, []);
    assert.deepEqual(report.stack_check.backend_warnings, []);
    assert.deepEqual(report.stack_check.checked_ids, report.recommendations.map(t => t.id));
    for (const t of report.recommendations) {
      assert.ok(t.hardware_backends.some(b => b === backend || b === "hardware-agnostic"));
      assert.ok(t.scale_regimes.includes(setup.scale));
      assert.ok(t.modalities.includes("text") || t.modalities.includes("modality-agnostic"));
    }
    const cases = [
      { name: "recommend_for_setup", args: setup, route: "recommend?" + new URLSearchParams(setup),
        cli: ["recommend", "--backend", backend, "--scale", setup.scale, "--modality", "text"], expected: report },
      { name: "search_techniques", args: { q: "muon", backend }, route: "techniques?q=muon&backend=" + backend,
        cli: ["search", "--backend", backend, "muon"], expected: db.searchTechniques({ q: "muon", backend }) },
      { name: "check_stack", args: { ids, backend }, route: "graph/check?ids=" + ids.join(",") + "&backend=" + backend,
        cli: ["check-stack", ids.join(","), "--backend", backend], expected: db.checkStack(ids, backend) },
    ];
    const apps = [createApp(db, createNodeAssetProvider()), createApp(memStore, createBundleAssetProvider(bundle))];
    for (const { name, args, route, cli, expected } of cases) {
      const output = execFileSync(process.execPath, ["--import", "tsx", "src/cli.ts", ...cli, "--json"], { encoding: "utf8" });
      assert.deepEqual(JSON.parse(output), expected);
      for (const app of apps) {
        const res = await app.request("/api/v1/" + route);
        assert.equal(res.status, 200);
        assert.deepEqual(await res.json(), expected);
        const rpc = await app.request("/mcp", {
          method: "POST",
          headers: { "Content-Type": "application/json", Accept: "application/json, text/event-stream" },
          body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/call", params: { name, arguments: args } }),
        });
        const json = await rpc.json() as { result: { content: Array<{ text: string }> } };
        const payload = JSON.parse(json.result.content[0].text);
        assert.deepEqual(payload, name === "check_stack" ? expected : { ...expected, applied_filters: args });
      }
    }
  });

  it("normalizes MCP aliases, explains failed filters and keeps compact results in rank order", async () => {
    for (const app of [createApp(db, createNodeAssetProvider()), createApp(memStore, createBundleAssetProvider(bundle))]) {
      const call = mcpClient(app);
      const search = "search_techniques";
      const recommend = "recommend_for_setup";
      const q = "Muon orthogonal momentum optimizer speedrun";
      const { items, total, applied_filters, aliased_params } = await call(search, { query: q, limit: 6 });
      assert.equal(items[0].id, "muon-optimizer");
      assert.deepEqual({ items, total }, db.searchTechniques({ q, limit: 6 }));
      assert.deepEqual(applied_filters, { q, limit: 6 });
      assert.deepEqual(aliased_params, { query: "q" });
      assert.deepEqual((await call(search, { query: q, q, limit: 6 })).items, items);
      const aliases = { scale_regime: "tiny-speedrun", hardware_backend: "cuda-ampere-ada", optimizes: "compute-efficiency" };
      const filters = { scale: "tiny-speedrun", backend: "cuda-ampere-ada", axis: "compute-efficiency" };
      for (const [name, key] of [[search, "items"], [recommend, "recommendations"]]) {
        const full = await call(name, filters);
        const brief = await call(name, { ...aliases, compact: true });
        assert.deepEqual(brief.applied_filters, filters);
        assert.deepEqual(brief.aliased_params, { scale_regime: "scale", hardware_backend: "backend", optimizes: "axis" });
        assert.ok(brief[key].length > 0);
        assert.deepEqual(brief[key].map(t => t.id), full[key].map(t => t.id));
        assert.ok(full[key][0].edges && !brief[key][0].edges);
        assert.ok(brief[key].every(t => t.evidence_tier && t.scale_regimes.includes(filters.scale)));
        assert.ok(JSON.stringify(brief[key]).length < JSON.stringify(full[key]).length);
        if (name === recommend) assert.deepEqual(brief.stack_check, full.stack_check);
        await call(name, { scale: "large", scale_regime: "tiny-speedrun" }, /Conflicting.*scale/);
        const resolved = await call(name, { hardware_backend: "RTX 3090", scale: "tiny" });
        assert.deepEqual(resolved.applied_filters, { backend: "cuda-ampere-ada", scale: "tiny-speedrun" });
        assert.deepEqual(resolved.resolved_aliases, { backend: "RTX 3090 -> cuda-ampere-ada", scale: "tiny -> tiny-speedrun" });
        const duplicate = await call(name, { backend: "cuda-ampere-ada", hardware_backend: "L4" });
        assert.equal(duplicate.resolved_aliases.backend, "L4 -> cuda-ampere-ada");
        await call(name, { hardware_backend: "banana-gpu" }, /Unknown backend.*cuda-ampere-ada/);
        await call(name, { scale: "small" }, /tiny-speedrun \(<500M\), small-mid \(500M-10B\), large \(10B-100B\), frontier \(100B\+\)/);
        await call(name, { scal: "tiny-speedrun" }, /Unrecognized.*scal/);
      }
      await call(search, { q, query: "different" }, /Conflicting.*query/);
      await call(search, { query: "  " }, /search term/);
      await call(search, { querry: "muon" }, /Unrecognized.*querry.*Supported keys.*query/);
      await call(search, { scale_regime: "tinyish" }, /Unknown scale.*tiny-speedrun/);
      await call(recommend, { scale_regime: "tiny-speedrun", hardware: "RTX 3090", params: 12000000, duration_s: 300 },
        /Unrecognized.*hardware.*params.*duration_s/);
    }
  });

  it("excludes previous picks, diversifies and canonicalizes budgets through REST and MCP", async () => {
    const exclude_ids = db.recommendForSetup({ limit: 3, budget_mode: "wall-clock" }).stack_check.checked_ids;
    const filters = { exclude_ids, diverse_categories: true, limit: 6, budget_mode: "wall-clock" as const };
    const expected = db.recommendForSetup(filters);
    assert.equal(new Set(expected.recommendations.map(t => t.category)).size, filters.limit);
    assert.ok(expected.recommendations.every(t => !exclude_ids.includes(t.id)));
    assert.deepEqual(expected.stack_check.conflicts, []);
    for (const app of [createApp(db, createNodeAssetProvider()), createApp(memStore, createBundleAssetProvider(bundle))]) {
      const call = mcpClient(app);
      for (const budget_mode of ["fixed-wallclock", "fixed_wall_clock", "fixed-wall-clock", "wallclock"]) {
        const report = await call("recommend_for_setup", { ...filters, budget_mode });
        assert.deepEqual(report, { ...expected, applied_filters: filters, resolved_aliases: { budget_mode: budget_mode + " -> wall-clock" } });
      }
      const first = await call("recommend_for_setup", { exclude_ids: exclude_ids[0], limit: 1, budget_mode: "wall-clock" });
      assert.deepEqual(first.stack_check.checked_ids, [exclude_ids[1]]);
      await call("recommend_for_setup", { budget_mode: "free" }, /Unknown budget_mode/);
      const url = "/api/v1/recommend?limit=6&budget_mode=fixed-wallclock&exclude_ids=" + exclude_ids.slice(0, 2).join(",")
        + "&exclude_ids=" + exclude_ids[2] + "&diverse_categories=";
      for (const value of ["true", "1", "false", "0"]) {
        const report = await (await app.request(url + value)).json();
        const diverse_categories = value === "true" || value === "1";
        assert.deepEqual(report, { ...db.recommendForSetup({ ...filters, diverse_categories }),
          resolved_aliases: { budget_mode: "fixed-wallclock -> wall-clock" } });
      }
      assert.equal((await app.request(url + "maybe")).status, 400);
    }
  });

  it("normalizes recommendation lists and rejects empty entries across REST and MCP", async () => {
    const categories = ["optimizers", "schedules-batching", "data-curation"];
    const scopes = ["config-only", "local-module", "optimizer-loop"];
    const lists = {
      category: categories, exclude_categories: categories,
      blast_radius: scopes, exclude_blast_radius: scopes,
      exclude_ids: db.recommendForSetup({ limit: 3 }).stack_check.checked_ids,
    };
    for (const app of [createApp(db, createNodeAssetProvider()), createApp(memStore, createBundleAssetProvider(bundle))]) {
      const call = mcpClient(app);
      for (const [key, ids] of Object.entries(lists)) {
        const expected = db.recommendForSetup({ [key]: ids });
        for (const input of [ids.join(", "), [ids.slice(0, 2).join(","), ids[2]]]) {
          const report = await call("recommend_for_setup", { [key]: input });
          assert.deepEqual(report.applied_filters[key], ids);
          assert.deepEqual(report.setup[key], ids);
          assert.deepEqual(report.stack_check.checked_ids, expected.stack_check.checked_ids);
          const query = new URLSearchParams();
          for (const value of [input].flat()) query.append(key, value);
          const rest = await app.request("/api/v1/recommend?" + query);
          assert.deepEqual(await rest.json(), expected);
        }
        const invalid = ids[0] + ", ," + ids[1];
        const error = key === "exclude_ids" ? /exclude_ids contains an empty technique ID/ : new RegExp(key + ".*empty");
        await call("recommend_for_setup", { [key]: invalid }, error);
        await call("recommend_for_setup", { [key]: [ids[0], " "] }, error);
        const res = await app.request("/api/v1/recommend?" + new URLSearchParams({ [key]: invalid }));
        assert.equal(res.status, 400);
        assert.match((await res.json()).error, error);
      }
    }
  });

  it("accepts compact stack aliases and warns once for verdict or coverage mismatches", async () => {
    const ids = ["muon-optimizer", "multi-token-prediction", "gated-attention"];
    const expected = db.checkStack(ids, "cuda-ampere-ada", "tiny-speedrun");
    assert.deepEqual(expected, memStore.checkStack(ids, "cuda-ampere-ada", "tiny-speedrun"));
    assert.deepEqual(expected.scale_warnings.map(w => w.id), ids.slice(1));
    assert.ok(expected.scale_warnings.every(w => w.requested_scale === "tiny-speedrun" && w.reason?.includes("tiny-speedrun")));
    assert.match(expected.scale_warnings[0].reason!, /large-scale-only/);
    assert.match(expected.scale_warnings[1].reason!, /coverage/);
    assert.deepEqual(db.checkStack(ids).scale_warnings, []);
    const small = ["absolute-sinusoidal-and-learned-pe"];
    assert.equal(db.checkStack(small).scale_warnings.length, 1);
    for (const scale of ["large", "frontier"]) {
      const warnings = db.checkStack(small, undefined, scale).scale_warnings;
      assert.equal(warnings.length, 1);
      assert.equal(warnings[0].requested_scale, scale);
      assert.match(warnings[0].reason!, /small-scale-only/);
    }
    for (const app of [createApp(db, createNodeAssetProvider()), createApp(memStore, createBundleAssetProvider(bundle))]) {
      const call = mcpClient(app);
      const args = { hardware: "L4", compact: true, scale: "tiny" };
      const resolved_aliases = { backend: "L4 -> cuda-ampere-ada", scale: "tiny -> tiny-speedrun" };
      const aliased_params = { hardware: "backend", technique: "ids" };
      const single = await call("check_stack", { ...args, technique: "muon-optimizer" });
      assert.deepEqual(single, { ...db.checkStack([ids[0]], "cuda-ampere-ada", "tiny-speedrun"), resolved_aliases, aliased_params });
      const report = await call("check_stack", { ...args, technique: ids });
      assert.deepEqual(report, { ...expected, resolved_aliases, aliased_params });
      await call("check_stack", { ...args, ids, technique: "other" }, /Conflicting/);
      await call("check_stack", { ...args, ids, hardware_backend: "tpu" }, /Conflicting/);
      await call("check_stack", { ids, scale: "small" }, /Unknown scale/);
      const url = "/api/v1/graph/check?ids=" + ids.join(",") + "&backend=L4&scale=";
      assert.deepEqual(await (await app.request(url + "tiny")).json(), { ...expected, resolved_aliases });
      assert.equal((await app.request(url + "small")).status, 400);
    }
  });

  it("checks each recipe stack at its declared scale in both stores", () => {
    for (const store of [db, memStore]) {
      for (const { id, techniques, scale_regime } of store.listRecipes()) {
        const expected = store.checkStack(techniques, undefined, scale_regime);
        assert.deepEqual(store.getRecipe(id)?.stack_check, expected, id);
      }
    }
  });

  it("validates setup scope, stack aliases and hardware resolution on both transports", async () => {
    const scope = {
      blast_radius: ["config-only", "local-module", "optimizer-loop"],
      exclude_blast_radius: "local-module",
      category: ["optimizers", "schedules-batching"],
      exclude_categories: ["scaling-laws", "data-curation"],
      budget_mode: "wall-clock" as const,
    };
    const ids = ["muon-optimizer", "fp8-blockwise-training"];
    for (const app of [createApp(db, createNodeAssetProvider()), createApp(memStore, createBundleAssetProvider(bundle))]) {
      const call = mcpClient(app);
      const result = await call("recommend_for_setup", scope);
      assert.deepEqual(result.applied_filters, scope);
      assert.deepEqual(result.recommendations, db.recommendForSetup(scope).recommendations);
      assert.ok(result.recommendations.length > 0);
      for (const t of result.recommendations) {
        assert.ok(["config-only", "optimizer-loop"].includes(t.blast_radius));
        const categories = [t.category, ...t.secondary_categories];
        assert.ok(categories.some(c => scope.category.includes(c)));
        assert.ok(categories.every(c => !scope.exclude_categories.includes(c)));
      }
      const params = new URLSearchParams();
      for (const [key, value] of Object.entries(scope)) params.set(key, String(value));
      params.set("backend", "H100");
      const rest = await (await app.request("/api/v1/recommend?" + params)).json();
      const expected = db.recommendForSetup({ ...scope, backend: "cuda-hopper-blackwell" });
      assert.deepEqual(rest.setup, expected.setup);
      assert.deepEqual(rest.recommendations, expected.recommendations);
      assert.equal(rest.resolved_aliases.backend, "H100 -> cuda-hopper-blackwell");
      const report = await call("check_stack", { techniques: ids, hardware_backend: "L4" });
      assert.deepEqual(report.aliased_params, { techniques: "ids", hardware_backend: "backend" });
      assert.deepEqual(report.resolved_aliases, { backend: "L4 -> cuda-ampere-ada" });
      assert.deepEqual(report.backend_warnings, db.checkStack(ids, "cuda-ampere-ada").backend_warnings);
      await call("check_stack", { ids, bad: 1 }, /Supported keys are ids, techniques, backend, hardware_backend/);
      await call("check_stack", { ids, backend: "banana-gpu" }, /Unknown backend/);
      await call("check_stack", { ids, techniques: ["qk-norm"] }, /Conflicting/);
      await call("check_stack", {}, /Supply "ids"/);
      await call("recommend_for_setup", { exclude_categories: ["optimizers", "oops"] }, /Unknown exclude_categories/);
      await call("recommend_for_setup", { blast_radius: [] }, /at least 1/);
      for (const route of ["graph/check?ids=qk-norm&backend=banana-gpu", "recommend?scale=small", "techniques?step_overhead=fast"]) {
        assert.equal((await app.request("/api/v1/" + route)).status, 400);
      }
    }
  });

  it("slices only real level-two headings and recognizes both guide formats", () => {
    const body = [
      "Intro", "## Mechanism & Clean-Room Architecture", "~~~python", "## fake", "~~~", "### nested", "code",
      "## Practitioner Gotchas & Code-vs-Paper Divergences", "details", "## When NOT to Use", "limits",
    ].join("\r\n");
    const selected = sliceMarkdownSections(body, ["PSEUDOCODE", "when_not_to_use"]);
    assert.equal(selected.available_sections.length, 3);
    assert.match(selected.body, /## fake\n~~~\n### nested/);
    assert.match(selected.body, /limits/);
    assert.doesNotMatch(selected.body, /Gotchas|Intro/);
    assert.match(sliceMarkdownSections(body, ["gotchas"]).body, /details/);
    assert.equal(sliceMarkdownSections(body, ["absent"]).body, "");
    const embedded = "## Mechanism and example\n~~~python\nstep()\n~~~";
    assert.equal(sliceMarkdownSections(embedded, ["pseudocode"]).body, embedded);
    const separate = embedded + "\n## Minimal Pseudocode\nexample";
    assert.equal(sliceMarkdownSections(separate, ["pseudocode"]).body, "## Minimal Pseudocode\nexample");
  });

  it("returns selected compact details, mixed batch results and live fuzzy suggestions", async () => {
    const id = "muon-optimizer";
    const sections = ["pseudocode", "knobs", "smoke_test"];
    for (const app of [createApp(db, createNodeAssetProvider()), createApp(memStore, createBundleAssetProvider(bundle))]) {
      const call = mcpClient(app);
      const full = await call("get_technique", { id });
      const brief = await call("get_technique", { id, compact: true, sections });
      assert.match(brief.body, /Pseudocode.*Knobs.*Smoke Test/s);
      assert.doesNotMatch(brief.body, /## Mechanism|## Practitioner Gotchas|## When NOT to Use/);
      assert.ok(brief.available_sections.some(title => title.includes("Practitioner Gotchas")));
      assert.ok(brief.observations.length && brief.observations.every(o => o.metric && o.delta && o.source_label && !o.source_url && !o.locator));
      assert.ok(brief.neighborhood.outgoing.length);
      for (const edge of [...brief.neighborhood.incoming, ...brief.neighborhood.outgoing]) {
        assert.deepEqual(Object.keys(edge).sort(), ["id", "rel"]);
      }
      assert.deepEqual(brief.used_in_recipes, full.used_in_recipes.map(r => r.id));
      assert.ok(JSON.stringify(brief).length < JSON.stringify(full).length);
      const url = "/api/v1/techniques/" + id + "?compact=true&sections=pseudocode,knobs&sections=smoke_test";
      assert.deepEqual(await (await app.request(url)).json(), brief);
      const batch = await call("get_techniques_batch", { ids: [id, "muon-optimzer", "qk-norm"], sections });
      assert.deepEqual(batch.items.map(t => t.id), [id, "qk-norm"]);
      assert.deepEqual(batch.items[0], brief);
      assert.equal(batch.not_found[0].id, "muon-optimzer");
      assert.equal(batch.not_found[0].suggestions.length, 3);
      assert.equal(batch.not_found[0].suggestions[0], id);
      assert.deepEqual(await call("get_techniques_batch", { ids: [id], compact: false }), { items: [full], not_found: [] });
      await call("get_techniques_batch", { ids: [] }, /at least 1/);
      await call("get_techniques_batch", { ids: Array(9).fill(id) }, /at most 8/);
      for (const [name, typo, expected] of [
        ["get_technique", "muon-optimzer", id], ["trace_lineage", "qk-nrom", "qk-norm"],
        ["get_recipe", "llama-3-stak", "llama-3-stack"], ["get_lab", "deepsek", "deepseek"],
        ["list_playbooks", "loss-spke-triage", "loss-spike-triage"],
      ]) await call(name, { id: typo }, new RegExp("Did you mean: .*" + expected));
      const missing = await app.request("/api/v1/labs/deepsek");
      assert.equal(missing.status, 404);
      assert.match((await missing.json()).error, /Did you mean: deepseek/);
    }
  });

  it("maintains search, stack-check, lineage, diagnose, and recipe-diff parity between SQLite and MemoryCatalogStore", () => {
    // 1. Multi-modal search
    const dbVision = db.searchTechniques({ modality: "robotics-action", q: "flow" });
    const memVision = memStore.searchTechniques({ modality: "robotics-action", q: "flow" });
    assert.ok(dbVision.total >= 2);
    assert.ok(memVision.total >= 2);
    assert.ok(dbVision.items.some((t) => t.id === "vla-action-tokenization-and-chunking"));
    assert.ok(memVision.items.some((t) => t.id === "vla-action-tokenization-and-chunking"));

    // 2. Stack conflict & prerequisite detection
    const stackIds = ["early-fusion-native-multimodal-chameleon", "janus-decoupled-visual-encoding"];
    const dbCheck = db.checkStack(stackIds);
    const memCheck = memStore.checkStack(stackIds);
    assert.deepEqual(memCheck.conflicts, dbCheck.conflicts);
    assert.equal(dbCheck.conflicts.length, 1);
    assert.equal(dbCheck.missing_prerequisites.length, memCheck.missing_prerequisites.length);
    assert.ok(dbCheck.missing_prerequisites.length >= 2);

    // 3. Lineage tracing
    const dbLineage = db.traceLineage("full-duplex-streaming-speech-moshi") as { ancestors: Array<{ id: string }> };
    const memLineage = memStore.traceLineage("full-duplex-streaming-speech-moshi") as { ancestors: Array<{ id: string }> };
    assert.deepEqual(
      memLineage.ancestors.map((a) => a.id),
      dbLineage.ancestors.map((a) => a.id),
    );
    assert.ok(dbLineage.ancestors.some((a) => a.id === "interleaved-text-speech-pretraining"));

    // 4. Symptom diagnosis
    const dbDiag = db.diagnoseSymptom("logit-explosion", "large");
    const memDiag = memStore.diagnoseSymptom("logit-explosion", "large");
    assert.equal(memDiag.interventions.length, dbDiag.interventions.length);
    assert.equal(memDiag.playbooks.length, dbDiag.playbooks.length);
    assert.ok(dbDiag.interventions.some((t) => t.id === "qk-norm"));

    // 5. Recipe diff
    const dbDiff = db.diffRecipes("llama-3-stack", "deepseek-v3-stack") as { shared: string[]; only_in_b: string[] };
    const memDiff = memStore.diffRecipes("llama-3-stack", "deepseek-v3-stack") as { shared: string[]; only_in_b: string[] };
    assert.deepEqual(memDiff.shared, dbDiff.shared);
    assert.deepEqual(memDiff.only_in_b, dbDiff.only_in_b);

    // 6. Frontier Labs parity
    const dbLabs = db.listLabs({ accelerator: "TPU" });
    const memLabs = memStore.listLabs({ accelerator: "TPU" });
    assert.deepEqual(
      memLabs.map((l) => l.id),
      dbLabs.map((l) => l.id),
    );
    assert.ok(dbLabs.some((l) => l.id === "google-deepmind"));
    assert.ok(dbLabs.some((l) => l.id === "anthropic"));
    assert.ok(dbLabs.some((l) => l.id === "apple-foundation"));
    assert.equal(db.getLab("deepseek")?.id, memStore.getLab("deepseek")?.id);
    assert.deepEqual(
      db.getLab("deepseek")?.documents.map((d) => d.id),
      memStore.getLab("deepseek")?.documents.map((d) => d.id),
    );
    assert.ok((db.getLab("deepseek")?.documents.length ?? 0) >= 1);
  });

  it("preserves source counts and all linked IDs when searching by a single association", () => {
    const technique = "aux-loss-free-moe-balancing";
    const shared = bundle.sources.find((s) => s.technique_ids.includes(technique) && s.technique_count > 1);
    assert.ok(shared, "expected a source shared by multiple techniques");
    assert.deepEqual(db.listSources(technique).find((s) => s.url === shared.url), shared);

    for (const q of [technique, "deepseek-v3-stack", " OpenAI "]) {
      assert.deepEqual(db.listSources(q), memStore.listSources(q), `source search mismatch for ${q}`);
    }
  });

  it("treats SQL wildcard characters literally in source searches", () => {
    for (const q of ["_", "%"]) {
      const actual = db.listSources(q);
      const expected = memStore.listSources(q);
      assert.equal(actual.length, expected.length, `source count mismatch for ${q}`);
      assert.deepEqual(actual, expected);
    }
  });

  it("finds every technique by its own id slug in both SQLite and MemoryCatalogStore", () => {
    const missedDb: string[] = [];
    const missedMem: string[] = [];
    for (const t of bundle.techniques) {
      const id = t.meta.id;
      if (!db.searchTechniques({ q: id, limit: 1000 }).items.some((item) => item.id === id)) {
        missedDb.push(id);
      }
      if (!memStore.searchTechniques({ q: id, limit: 1000 }).items.some((item) => item.id === id)) {
        missedMem.push(id);
      }
    }
    assert.deepEqual(missedDb, [], `SQLite missed technique IDs: ${missedDb.slice(0, 10).join(", ")}`);
    assert.deepEqual(missedMem, [], `MemoryCatalogStore missed technique IDs: ${missedMem.slice(0, 10).join(", ")}`);
  });

  it("maintains case-insensitive tag filter parity between SQLite and MemoryCatalogStore", () => {
    const cases: Array<[Record<string, string>, Record<string, string>]> = [
      [{ modality: "TEXT" }, { modality: "text" }],
      [{ scale: "FRONTIER" }, { scale: "frontier" }],
      [{ axis: "STABILITY" }, { axis: "stability" }],
      [{ symptom: "LOSS-SPIKE" }, { symptom: "loss-spike" }],
      [{ category: "ATTENTION-MECHANISMS" }, { category: "attention-mechanisms" }],
    ];
    for (const [upper, lower] of cases) {
      const dbUpper = db.searchTechniques({ ...upper, limit: 1000 });
      const dbLower = db.searchTechniques({ ...lower, limit: 1000 });
      const memUpper = memStore.searchTechniques({ ...upper, limit: 1000 });
      const memLower = memStore.searchTechniques({ ...lower, limit: 1000 });

      assert.ok(dbUpper.total > 0, `expected matches for ${JSON.stringify(upper)}`);
      assert.equal(dbUpper.total, dbLower.total, `SQLite case mismatch for ${JSON.stringify(upper)}`);
      assert.equal(memUpper.total, memLower.total, `Memory case mismatch for ${JSON.stringify(upper)}`);
      assert.deepEqual(
        memUpper.items.map((t) => t.id).sort(),
        dbUpper.items.map((t) => t.id).sort(),
        `store parity mismatch for ${JSON.stringify(upper)}`,
      );
    }
  });

  it("handles FTS operator literals, hyphenated/backslash queries, and punctuation-only queries consistently", () => {
    const totalCount = bundle.techniques.length;

    // Quoted operator words must filter as literal search terms rather than being stripped into an empty query
    const dbNot = db.searchTechniques({ q: "not", limit: 1000 });
    const memNot = memStore.searchTechniques({ q: "not", limit: 1000 });
    assert.ok(dbNot.total > 0 && dbNot.total < totalCount, `SQLite q="not" should filter results, got ${dbNot.total}`);
    assert.equal(memNot.total, dbNot.total, `Memory q="not" count mismatch: ${memNot.total} vs ${dbNot.total}`);

    // Hyphenated queries preserve phrase precision (not split into broad AND bags)
    const dbZLoss = db.searchTechniques({ q: "z-loss", limit: 1000 });
    const memZLoss = memStore.searchTechniques({ q: "z-loss", limit: 1000 });
    assert.ok(dbZLoss.total > 0 && dbZLoss.total < 30, `SQLite q="z-loss" lost phrase precision: ${dbZLoss.total}`);
    assert.equal(memZLoss.total, dbZLoss.total, `Memory q="z-loss" count mismatch: ${memZLoss.total} vs ${dbZLoss.total}`);
    assert.equal(dbZLoss.items[0]?.id, "z-loss");
    assert.ok(memZLoss.items.slice(0, 3).some((item) => item.id === "z-loss"));

    const dbMtp = db.searchTechniques({ q: "multi-token-prediction", limit: 1000 });
    const memMtp = memStore.searchTechniques({ q: "multi-token-prediction", limit: 1000 });
    assert.ok(dbMtp.total > 0 && dbMtp.total < 20, `SQLite q="multi-token-prediction" lost phrase precision: ${dbMtp.total}`);
    assert.equal(memMtp.total, dbMtp.total, `Memory q="multi-token-prediction" count mismatch: ${memMtp.total} vs ${dbMtp.total}`);
    assert.equal(dbMtp.items[0]?.id, "multi-token-prediction");
    assert.ok(memMtp.items.slice(0, 3).some((item) => item.id === "multi-token-prediction"));

    // Versioned and decimal queries preserve phrase precision across both stores
    for (const [q, expectedMax, expectedId] of [
      ["v3.2", 5, "deepseek-sparse-attention-dsa"],
      ["deepseek-v3.2", 5, "deepseek-sparse-attention-dsa"],
      ["1.58", 5, "bitnet-158-qat-from-scratch"],
    ] as const) {
      const dbRes = db.searchTechniques({ q, limit: 1000 });
      const memRes = memStore.searchTechniques({ q, limit: 1000 });
      assert.ok(dbRes.total > 0 && dbRes.total <= expectedMax, `SQLite q=${JSON.stringify(q)} lost phrase precision: ${dbRes.total}`);
      assert.equal(memRes.total, dbRes.total, `Memory q=${JSON.stringify(q)} count mismatch: ${memRes.total} vs ${dbRes.total}`);
      assert.deepEqual(
        memRes.items.map((item) => item.id).sort(),
        dbRes.items.map((item) => item.id).sort(),
        `ID parity mismatch for q=${JSON.stringify(q)}`,
      );
      assert.ok(dbRes.items.some((item) => item.id === expectedId), `expected ${expectedId} for q=${JSON.stringify(q)}`);
    }

    // Fresh MemoryCatalogStore lazily populates and caches search text only when a non-empty q runs
    let aliasReads = 0;
    const spiedBundle: WorkerBundle = {
      ...bundle,
      techniques: bundle.techniques.map((t) => {
        const meta = Object.create(t.meta) as typeof t.meta;
        Object.defineProperty(meta, "aliases", {
          enumerable: true,
          get() {
            aliasReads += 1;
            return t.meta.aliases;
          },
        });
        return { ...t, meta };
      }),
    };
    const freshMem = new MemoryCatalogStore(spiedBundle);
    assert.equal(aliasReads, 0, "constructor must not eagerly normalize search text");
    assert.ok(freshMem.searchTechniques({ category: "attention-mechanisms", limit: 1000 }).total > 0);
    assert.equal(freshMem.searchTechniques({ q: "...", limit: 1000 }).total, totalCount);
    assert.equal(aliasReads, 0, "non-q and punctuation-only queries must not normalize search text");

    const filteredMem = freshMem.searchTechniques({ modality: "robotics-action", q: "flow", limit: 1000 });
    assert.ok(filteredMem.items.some((item) => item.id === "vla-action-tokenization-and-chunking"));
    assert.ok(aliasReads > 0 && aliasReads < totalCount, `filtered q should normalize only matching subset, got ${aliasReads}`);

    const coldVersioned = freshMem.searchTechniques({ q: "deepseek-v3.2", limit: 1000 });
    assert.equal(aliasReads, totalCount, "unfiltered q should lazily normalize remaining techniques");
    const warmVersioned = freshMem.searchTechniques({ q: "deepseek-v3.2", limit: 1000 });
    assert.equal(aliasReads, totalCount, "subsequent q searches must reuse cached normalized text");
    assert.deepEqual(warmVersioned, coldVersioned);
    assert.deepEqual(
      coldVersioned.items.map((item) => item.id).sort(),
      db.searchTechniques({ q: "deepseek-v3.2", limit: 1000 }).items.map((item) => item.id).sort(),
    );

    // Hyphenated multi-word queries and backslash-separated queries should return valid matches in both stores
    for (const q of ["loss-spike", "kv-cache", "qk\\norm"]) {
      const dbRes = db.searchTechniques({ q, limit: 1000 });
      const memRes = memStore.searchTechniques({ q, limit: 1000 });
      assert.ok(dbRes.total > 0, `SQLite expected hits for ${q}`);
      assert.ok(memRes.total > 0, `Memory expected hits for ${q}`);
    }

    // Empty and punctuation-only queries should be treated identically as unfiltered queries
    for (const q of ["", "   ", "---", "...", "!!!", "\\", '""']) {
      const dbRes = db.searchTechniques({ q, limit: 1000 });
      const memRes = memStore.searchTechniques({ q, limit: 1000 });
      assert.equal(dbRes.total, totalCount, `SQLite punctuation query ${JSON.stringify(q)} should not filter`);
      assert.equal(memRes.total, totalCount, `Memory punctuation query ${JSON.stringify(q)} should not filter`);
    }
  });

  it("guards non-finite numeric search params against crashes and parity drift", () => {
    const totalCount = bundle.techniques.length;
    const cases = [
      { limit: Number.NaN },
      { limit: Number.POSITIVE_INFINITY },
      { limit: Number.NEGATIVE_INFINITY },
      { offset: Number.NaN },
      { offset: Number.POSITIVE_INFINITY },
      { era_min: Number.NaN, era_max: Number.NaN },
    ];
    for (const params of cases) {
      const dbRes = db.searchTechniques(params);
      const memRes = memStore.searchTechniques(params);
      assert.equal(dbRes.total, totalCount, `SQLite total mismatch for ${JSON.stringify(params)}`);
      assert.equal(memRes.total, totalCount, `Memory total mismatch for ${JSON.stringify(params)}`);
      assert.equal(dbRes.items.length, 50, `SQLite default limit fallback mismatch for ${JSON.stringify(params)}`);
      assert.equal(memRes.items.length, 50, `Memory default limit fallback mismatch for ${JSON.stringify(params)}`);
    }

    // Large finite offset >= 2^63 must clamp safely instead of triggering SQLite datatype mismatch
    const dbHugeOffset = db.searchTechniques({ offset: 1e20 });
    const memHugeOffset = memStore.searchTechniques({ offset: 1e20 });
    assert.equal(dbHugeOffset.total, totalCount);
    assert.equal(memHugeOffset.total, totalCount);
    assert.equal(dbHugeOffset.items.length, 0);
    assert.equal(memHugeOffset.items.length, 0);

    // Float and negative limit/offset values truncate and clamp consistently across both stores
    const dbFloatNeg = db.searchTechniques({ limit: 1.9, offset: -5 });
    const memFloatNeg = memStore.searchTechniques({ limit: 1.9, offset: -5 });
    assert.equal(dbFloatNeg.items.length, 1);
    assert.equal(memFloatNeg.items.length, 1);
    assert.equal(dbFloatNeg.items[0]?.id, memFloatNeg.items[0]?.id);

    const dbZeroLimit = db.searchTechniques({ limit: 0, offset: 1.9 });
    const memZeroLimit = memStore.searchTechniques({ limit: 0, offset: 1.9 });
    assert.equal(dbZeroLimit.items.length, 1);
    assert.equal(memZeroLimit.items.length, 1);
    assert.equal(dbZeroLimit.items[0]?.id, memZeroLimit.items[0]?.id);
  });

  it("serves all HTTP API, OpenAPI, Scalar, UI, and Streamable HTTP /mcp endpoints cleanly on both stores", async () => {
    const apps = [
      { label: "node-sqlite", app: createApp(db, createNodeAssetProvider()) },
      { label: "worker-memory", app: createApp(memStore, createBundleAssetProvider(bundle)) },
    ];

    const getRoutes = [
      "/",
      "/styles.css",
      "/app.js",
      "/search-scoring.js",
      "/static/v1/search-text.json",
      "/static/v1/techniques.json",
      "/favicon.svg",
      "/AGENTS.md",
      "/llms.txt",
      "/docs/",
      "/api/v1/openapi.json",
      "/api/v1/manifest.json",
      "/api/v1/index.jsonl",
      "/api/v1/graph.json",
      "/api/v1/techniques?limit=1000",
      "/api/v1/techniques/qk-norm",
      "/api/v1/graph/check?ids=muon-optimizer,qk-norm,fp8-blockwise-training",
      "/api/v1/graph/lineage/qk-norm",
      "/api/v1/diagnose/loss-spike",
      "/api/v1/recipes",
      "/api/v1/recipes/deepseek-v3-stack",
      "/api/v1/recipes/diff?a=sd3-flux-mmdit-stack&b=pi0-vla-robotics-stack",
      "/api/v1/playbooks",
      "/api/v1/open-problems",
      "/api/v1/labs",
      "/api/v1/labs?accelerator=TPU",
      "/api/v1/labs/deepseek",
      "/api/v1/sources?q=arxiv",
    ];

    for (const { label, app } of apps) {
      for (const route of getRoutes) {
        const res = await app.request(route);
        assert.equal(res.status, 200, `${label} failed on GET ${route}`);
      }

      // Verify Scalar /docs/ includes back-to-home navigation bar
      const docsRes = await app.request("/docs/");
      assert.equal(docsRes.status, 200);
      const docsHtml = await docsRes.text();
      assert.ok(docsHtml.includes('href="/"'), `${label} /docs/ should include home navigation link`);

      // Large finite offset must return 200 OK cleanly over HTTP on both stores
      const hugeOffsetRes = await app.request("/api/v1/techniques?offset=1e20");
      assert.equal(hugeOffsetRes.status, 200, `${label} expected 200 for offset=1e20`);
      const hugeOffsetJson = (await hugeOffsetRes.json()) as { total: number; items: unknown[] };
      assert.equal(hugeOffsetJson.total, bundle.techniques.length);
      assert.equal(hugeOffsetJson.items.length, 0);

      // 404 check
      const notFound = await app.request("/api/v1/techniques/does-not-exist-xyz");
      assert.equal(notFound.status, 404, `${label} expected 404 for unknown technique`);

      // Stateless Streamable HTTP /mcp method semantics:
      // - GET with Accept: text/event-stream (or non-HTML clients) must return 405 + Allow: POST, OPTIONS
      //   so MCP client SDKs stop polling GET /mcp instead of looping.
      for (const headers of [
        { Accept: "text/event-stream" },
        { Accept: "application/json, text/event-stream" },
        { Accept: "application/json" },
        {},
      ] as Array<Record<string, string>>) {
        const sseRes = await app.request("/mcp", { method: "GET", headers });
        assert.equal(sseRes.status, 405, `${label} expected 405 on GET /mcp with headers ${JSON.stringify(headers)}`);
        assert.equal(sseRes.headers.get("allow"), "POST, OPTIONS", `${label} missing Allow header on GET /mcp`);
        const sseBody = (await sseRes.json()) as { jsonrpc: string; error: { code: number } };
        assert.equal(sseBody.jsonrpc, "2.0");
        assert.equal(sseBody.error.code, -32000);
      }

      // - Human browser visits (Accept: text/html without SSE) still receive 200 discovery info
      const browserRes = await app.request("/mcp", {
        method: "GET",
        headers: { Accept: "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8" },
      });
      assert.equal(browserRes.status, 200, `${label} expected 200 on browser GET /mcp`);
      const browserJson = (await browserRes.json()) as { endpoint: string; protocol: string };
      assert.equal(browserJson.endpoint, "/mcp");

      // - DELETE (and other non-POST methods) return 405 + Allow: POST, OPTIONS cleanly on stateless server
      for (const method of ["DELETE", "PUT"] as const) {
        const unsupportedRes = await app.request("/mcp", { method });
        assert.equal(unsupportedRes.status, 405, `${label} expected 405 on ${method} /mcp`);
        assert.equal(unsupportedRes.headers.get("allow"), "POST, OPTIONS", `${label} missing Allow header on ${method} /mcp`);
      }

      // - OPTIONS CORS preflight succeeds cleanly
      const optionsRes = await app.request("/mcp", {
        method: "OPTIONS",
        headers: { Origin: "https://example.com", "Access-Control-Request-Method": "POST" },
      });
      assert.equal(optionsRes.status, 204, `${label} expected 204 on OPTIONS /mcp`);

      // Streamable HTTP MCP tools/list + tools/call
      const listRes = await app.request("/mcp", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json, text/event-stream",
        },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list", params: {} }),
      });
      assert.equal(listRes.status, 200);
      const listJson = (await listRes.json()) as { result: { tools: Array<{ name: string }> } };
      assert.equal(listJson.result.tools.length, 15, `${label} expected 15 MCP tools`);

      const callRes = await app.request("/mcp", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json, text/event-stream",
        },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 2,
          method: "tools/call",
          params: {
            name: "diagnose_symptom",
            arguments: { symptom: "logit-explosion", scale: "large" },
          },
        }),
      });
      assert.equal(callRes.status, 200);
      const callJson = (await callRes.json()) as { result: { content: Array<{ text: string }> } };
      const diag = JSON.parse(callJson.result.content[0].text) as { interventions: Array<{ id: string }> };
      assert.ok(diag.interventions.some((t) => t.id === "qk-norm"));
    }
  });

  it("normalizes diagnoseSymptom inputs and guards blank symptoms across stores, HTTP, and MCP", async () => {
    const canonical = db.diagnoseSymptom("loss-spike");
    const canonicalLarge = db.diagnoseSymptom("loss-spike", "large");
    assert.ok(canonical.interventions.length > 0);
    assert.ok(canonical.playbooks.length > 0);
    assert.ok(canonicalLarge.interventions.length > 0);

    for (const store of [db, memStore]) {
      assert.deepEqual(store.diagnoseSymptom("LOSS-SPIKE"), canonical);
      assert.deepEqual(store.diagnoseSymptom("  Loss-Spike  "), canonical);
      assert.deepEqual(store.diagnoseSymptom("loss-spike", ""), canonical);
      assert.deepEqual(store.diagnoseSymptom("loss-spike", "   "), canonical);
      assert.deepEqual(store.diagnoseSymptom("  Loss-Spike  ", "  LARGE  "), canonicalLarge);

      for (const blank of ["", "   "]) {
        assert.deepEqual(store.diagnoseSymptom(blank), {
          symptom: "",
          scale: "all",
          interventions: [],
          playbooks: [],
        });
        assert.deepEqual(store.diagnoseSymptom(blank, " LARGE "), {
          symptom: "",
          scale: "large",
          interventions: [],
          playbooks: [],
        });
      }
    }

    const apps = [createApp(db, createNodeAssetProvider()), createApp(memStore, createBundleAssetProvider(bundle))];
    for (const app of apps) {
      const httpRes = await app.request("/api/v1/diagnose/LOSS-SPIKE?scale=LARGE");
      assert.equal(httpRes.status, 200);
      assert.deepEqual(await httpRes.json(), canonicalLarge);

      const mcpRes = await app.request("/mcp", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "application/json, text/event-stream" },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 1,
          method: "tools/call",
          params: { name: "diagnose_symptom", arguments: { symptom: "LOSS-SPIKE", scale: "LARGE" } },
        }),
      });
      assert.equal(mcpRes.status, 200);
      const mcpJson = (await mcpRes.json()) as { result: { content: Array<{ text: string }> } };
      assert.deepEqual(JSON.parse(mcpJson.result.content[0].text), canonicalLarge);
    }
  });

  it("maintains exact ordering and detail parity between SQLite and MemoryCatalogStore across the corpus", () => {
    assert.deepEqual(memStore.listLabs(), db.listLabs());
    assert.deepEqual(memStore.listRecipes(), db.listRecipes());
    assert.deepEqual(memStore.listPlaybooks(), db.listPlaybooks());
    assert.deepEqual(memStore.listOpenProblems(), db.listOpenProblems());

    const symptoms = [...new Set(bundle.playbooks.flatMap((p) => p.meta.symptoms))];
    for (const symptom of symptoms) {
      assert.deepEqual(memStore.diagnoseSymptom(symptom), db.diagnoseSymptom(symptom), `diagnoseSymptom parity for ${symptom}`);
    }

    for (const t of bundle.techniques) {
      assert.deepEqual(memStore.getTechnique(t.meta.id), db.getTechnique(t.meta.id), `getTechnique parity for ${t.meta.id}`);
      assert.deepEqual(memStore.traceLineage(t.meta.id), db.traceLineage(t.meta.id), `traceLineage parity for ${t.meta.id}`);
    }

    for (const l of bundle.labs) {
      assert.deepEqual(memStore.getLab(l.meta.id), db.getLab(l.meta.id), `getLab parity for ${l.meta.id}`);
    }

    for (const [a, b] of [
      ["deepseek-v4-stack", "nemotron-3-stack"],
      ["glm-4-5-stack", "nemotron-3-stack"],
      ["glm-5-stack", "nemotron-3-stack"],
    ] as const) {
      assert.deepEqual(memStore.diffRecipes(a, b), db.diffRecipes(a, b), `diffRecipes parity for ${a} -> ${b}`);
    }
  });
});
