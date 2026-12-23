import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { before, describe, it } from "node:test";
import { buildCatalog, DB_PATH } from "../src/build.ts";
import { ROOT_DIR } from "../src/schema.ts";

function runCli(args: string[]) {
  return spawnSync(process.execPath, ["--import", "tsx", "src/cli.ts", ...args], {
    cwd: ROOT_DIR,
    encoding: "utf8",
  });
}

function runCliJson<T>(args: string[]): T {
  const stdout = execFileSync(process.execPath, ["--import", "tsx", "src/cli.ts", ...args], {
    cwd: ROOT_DIR,
    encoding: "utf8",
  });
  return JSON.parse(stdout) as T;
}

describe("pretrain-index CLI argument parsing", () => {
  before(() => {
    if (!existsSync(DB_PATH)) {
      buildCatalog();
    }
  });

  it("preserves search queries when --json precedes the query and supports --flag=value", () => {
    const afterFlag = runCliJson<{ total: number; items: Array<{ id: string }> }>(["search", "muon", "--json"]);
    const beforeFlag = runCliJson<{ total: number; items: Array<{ id: string }> }>(["search", "--json", "muon"]);
    const globalFlag = runCliJson<{ total: number; items: Array<{ id: string }> }>(["--json", "search", "muon"]);

    assert.ok(afterFlag.total > 0 && afterFlag.total < 100);
    assert.deepEqual(beforeFlag, afterFlag);
    assert.deepEqual(globalFlag, afterFlag);

    const eqFilter = runCliJson<{ total: number; items: Array<{ id: string; category: string }> }>([
      "search",
      "--category=attention-mechanisms",
      "--limit=3",
      "--json",
    ]);
    const spaceFilter = runCliJson<{ total: number; items: Array<{ id: string; category: string }> }>([
      "search",
      "--category",
      "attention-mechanisms",
      "--limit",
      "3",
      "--json",
    ]);
    assert.ok(eqFilter.total > 0 && eqFilter.total < 100);
    assert.equal(eqFilter.items.length, 3);
    assert.deepEqual(eqFilter, spaceFilter);
  });

  it("parses positional arguments regardless of flag placement across get, diagnose, lineage, diff-recipes, labs, lab, and check-stack", () => {
    const tech = runCliJson<{ id: string }>(["get", "--json", "qk-norm"]);
    assert.equal(tech.id, "qk-norm");

    const diagSpace = runCliJson<{ symptom: string; scale: string; interventions: Array<{ id: string }>; playbooks: unknown[] }>([
      "diagnose",
      "--scale",
      "large",
      "logit-explosion",
      "--json",
    ]);
    const diagEq = runCliJson<{ symptom: string; scale: string; interventions: Array<{ id: string }>; playbooks: unknown[] }>([
      "diagnose",
      "--json",
      "--scale=large",
      "logit-explosion",
    ]);
    assert.equal(diagSpace.symptom, "logit-explosion");
    assert.equal(diagSpace.scale, "large");
    assert.ok(diagSpace.interventions.some((t) => t.id === "qk-norm"));
    assert.ok(diagSpace.playbooks.length > 0);
    assert.deepEqual(diagEq, diagSpace);

    const lineage = runCliJson<{ root: { id: string } }>(["lineage", "--json", "qk-norm"]);
    assert.equal(lineage.root.id, "qk-norm");

    const diffBefore = runCliJson<{ recipe_a: { id: string }; recipe_b: { id: string } }>([
      "diff-recipes",
      "--json",
      "llama-3-stack",
      "deepseek-v3-stack",
    ]);
    const diffMiddle = runCliJson<{ recipe_a: { id: string }; recipe_b: { id: string } }>([
      "diff-recipes",
      "llama-3-stack",
      "--json",
      "deepseek-v3-stack",
    ]);
    assert.equal(diffBefore.recipe_a.id, "llama-3-stack");
    assert.equal(diffBefore.recipe_b.id, "deepseek-v3-stack");
    assert.deepEqual(diffMiddle, diffBefore);

    const labsQuery = runCliJson<{ items: Array<{ id: string }> }>(["labs", "--json", "deepseek"]);
    const labsQueryAfter = runCliJson<{ items: Array<{ id: string }> }>(["labs", "deepseek", "--json"]);
    assert.ok(labsQuery.items.length > 0 && labsQuery.items.length < 24);
    assert.ok(labsQuery.items.some((l) => l.id === "deepseek"));
    assert.deepEqual(labsQuery, labsQueryAfter);

    const labsAccEq = runCliJson<{ items: Array<{ id: string }> }>(["labs", "--accelerator=TPU", "--json"]);
    const labsAccSpace = runCliJson<{ items: Array<{ id: string }> }>(["labs", "--accelerator", "TPU", "--json"]);
    assert.ok(labsAccEq.items.length > 0 && labsAccEq.items.length < 24);
    assert.deepEqual(labsAccEq, labsAccSpace);

    const lab = runCliJson<{ id: string }>(["lab", "--json", "deepseek"]);
    assert.equal(lab.id, "deepseek");

    const stack = runCliJson<{ checked_ids: string[] }>(["check-stack", "--json", "--backend=tpu", "muon-optimizer", "qk-norm"]);
    assert.deepEqual(stack.checked_ids, ["muon-optimizer", "qk-norm"]);

    const rec = runCliJson<{ setup: { backend: string; limit: number }; recommendations: unknown[] }>([
      "recommend",
      "--backend=tpu",
      "--limit=2",
      "--json",
    ]);
    assert.equal(rec.setup.backend, "tpu");
    assert.equal(rec.setup.limit, 2);
    assert.ok(Array.isArray(rec.recommendations) && rec.recommendations.length > 0 && rec.recommendations.length <= 2);
  });

  it("handles --help on subcommands and rejects unknown flags or invalid --limit/--offset values", () => {
    const subHelp = runCli(["search", "--help"]);
    assert.equal(subHelp.status, 0);
    assert.match(subHelp.stdout, /Usage:/);

    const unknownFlag = runCli(["search", "--catgory", "attention-mechanisms"]);
    assert.equal(unknownFlag.status, 1);
    assert.match(unknownFlag.stderr, /--catgory/);

    const missingValue = runCli(["search", "--scale"]);
    assert.equal(missingValue.status, 1);
    assert.match(missingValue.stderr, /--scale/);

    const badLimit = runCli(["search", "--limit", "abc"]);
    assert.equal(badLimit.status, 1);
    assert.match(badLimit.stderr, /--limit/);

    const badOffset = runCli(["search", "--offset", "-1"]);
    assert.equal(badOffset.status, 1);
    assert.match(badOffset.stderr, /--offset/);
  });
});
