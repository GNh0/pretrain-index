import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { cpSync, mkdtempSync, readFileSync, rmSync, statSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { CatalogDB } from "../src/db.ts";
import { ROOT_DIR } from "../src/schema.ts";

test("Hugging Face export ships the CC0 dataset license and citation", (t) => {
  const cwd = mkdtempSync(join(ROOT_DIR, ".test export-"));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  const out = join(cwd, "dataset");
  execFileSync(process.execPath, ["--import", "tsx", "scripts/export-hf-dataset.ts", "--out", out], { cwd: ROOT_DIR });
  const read = (file: string) => readFileSync(join(out, file), "utf8");
  assert.equal(read("LICENSE"), readFileSync(join(ROOT_DIR, "LICENSES/CC0-1.0.txt"), "utf8"));
  assert.match(read("README.md"), /^license: cc0-1\.0$/m);
  assert.match(read("CITATION.cff"), /^license: CC0-1\.0$/m);
});

test("catalog commands run from a clean checkout with spaces in its path", async (t) => {
  // Stay under the project for dependency resolution, but never reuse its generated artifacts.
  const cwd = mkdtempSync(join(ROOT_DIR, ".test checkout-"));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  const inputs = ["src", "web", "taxonomy.yaml", "AGENTS.md", "techniques", "recipes", "playbooks", "open-problems", "labs"];
  for (const name of inputs) {
    cpSync(join(ROOT_DIR, name), join(cwd, name), { recursive: true });
  }
  const run = (file: string) => execFileSync(process.execPath, ["--import", "tsx", file], { cwd });

  await t.test("build writes the database, manifest and worker bundle", () => {
    run("src/build.ts");
    const db = new CatalogDB(join(cwd, ".generated/catalog.sqlite"));
    try {
      assert.equal(db.getTechnique("muon-optimizer")?.step_overhead, "high-unless-fused");
      assert.ok(db.searchTechniques({ step_overhead: "high-unless-fused", limit: 1000 }).items.some(t => t.id === "muon-optimizer"));
    } finally {
      db.close();
    }
    const lines = readFileSync(join(cwd, ".generated/static/index.jsonl"), "utf8").trim().split("\n");
    assert.equal(lines.map(line => JSON.parse(line)).find(row => row.id === "muon-optimizer").step_overhead, "high-unless-fused");
    assert.ok(statSync(join(cwd, ".generated/catalog.sqlite")).size > 0);
    const manifest = JSON.parse(readFileSync(join(cwd, ".generated/static/manifest.json"), "utf8"));
    const bundle = JSON.parse(readFileSync(join(cwd, ".generated/worker-bundle.json"), "utf8"));
    assert.ok(manifest.counts.techniques > 0);
    assert.equal(bundle.techniques.length, manifest.counts.techniques);
  });

  run("src/generate-sources.ts");
  const sources = readFileSync(join(cwd, "SOURCES.md"), "utf8");
  await t.test("generate:sources writes repository-relative Markdown links", () => {
    const links = [...sources.matchAll(/\]\(((?:techniques|recipes|labs)[/\\][^)]+)\)/g)];
    assert.ok(links.length > 0);
    for (const [, path] of links) {
      assert.doesNotMatch(path, /\\/);
      assert.ok(statSync(join(cwd, path)).isFile());
    }
  });

  await t.test("generate:sources prefers a declared title over a longer observation label", () => {
    const row = sources.split("\n").find(line => line.includes("](https://arxiv.org/abs/2407.21783)"));
    assert.ok(row);
    assert.ok(row.startsWith("| [The Llama 3 Herd of Models]("), row.split(" | ")[0]);
    assert.ok(row.includes("benchmark-decontamination-and-canary-probes"));
  });
});
