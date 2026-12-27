import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { before, describe, it } from "node:test";
import { buildCatalog, DB_PATH } from "../src/build.ts";
import type { SetupParams, TechniqueCard } from "../src/store.ts";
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

  it("applies scope and budget flags, accepts repeated lists and echoes accelerator aliases", () => {
    const report = runCliJson<{ setup: SetupParams; recommendations: TechniqueCard[]; resolved_aliases: Record<string, string> }>([
      "recommend", "--backend=L4", "--scale", "tiny", "--budget-mode", "wall-clock",
      "--category", "optimizers", "--category", "schedules-batching", "--exclude-categories=scaling-laws,data-curation",
      "--blast-radius=config-only,local-module,optimizer-loop", "--exclude-blast-radius=local-module", "--json",
    ]);
    assert.equal(report.setup.budget_mode, "wall-clock");
    assert.equal(report.setup.backend, "cuda-ampere-ada");
    assert.equal(report.setup.scale, "tiny-speedrun");
    assert.deepEqual(report.resolved_aliases, { backend: "L4 -> cuda-ampere-ada", scale: "tiny -> tiny-speedrun" });
    assert.ok(report.recommendations.length);
    for (const t of report.recommendations) {
      assert.ok(["optimizer-loop", "config-only"].includes(t.blast_radius));
      const categories = [t.category, ...t.secondary_categories];
      assert.ok(categories.some(c => ["optimizers", "schedules-batching"].includes(c)));
      assert.ok(categories.every(c => !["scaling-laws", "data-curation"].includes(c)));
    }
    const result = runCliJson<{ items: TechniqueCard[] }>([
      "search", "muon optimizer short training", "--backend=H100", "--blast-radius=optimizer-loop", "--json",
    ]);
    assert.equal(result.items[0].id, "muon-optimizer");
    assert.ok(result.items.every(t => t.blast_radius === "optimizer-loop"));
    const stack = runCliJson<{ backend_warnings: { requested_backend: string }[] }>([
      "check-stack", "fp8-blockwise-training", "--backend=L4", "--json",
    ]);
    assert.equal(stack.backend_warnings[0].requested_backend, "cuda-ampere-ada");
    for (const command of ["search", "recommend"]) {
      const data = runCliJson<{ items?: TechniqueCard[]; recommendations?: TechniqueCard[] }>([command, "--step-overhead=low", "--json"]);
      assert.ok((data.items ?? data.recommendations)!.every(t => t.step_overhead === "low"));
    }
  });

  it("surfaces mixed observations and supports parallel exploration with comma-separated and repeated exclusions", () => {
    const search = runCliJson<{ items: TechniqueCard[] }>(["search", "wsd-schedule", "--json", "--limit=1"]);
    assert.deepEqual(search.items[0].observation_outcomes, { positive: 2, mixed: 1 });
    const args = ["recommend", "--json", "--limit=5", "--budget-mode=fixed-wallclock", "--diverse-categories"];
    const first = runCliJson<{ recommendations: TechniqueCard[] }>(args);
    const excluded = first.recommendations.slice(0, 3).map(t => t.id);
    const next = runCliJson<{ setup: SetupParams; recommendations: TechniqueCard[]; resolved_aliases: Record<string, string> }>([
      ...args, "--exclude-ids", excluded.slice(0, 2).join(","), "--exclude-ids=" + excluded[2],
    ]);
    assert.deepEqual(next.setup.exclude_ids, excluded);
    assert.equal(next.setup.diverse_categories, true);
    assert.equal(next.setup.budget_mode, "wall-clock");
    assert.equal(next.resolved_aliases.budget_mode, "fixed-wallclock -> wall-clock");
    assert.equal(new Set(next.recommendations.map(t => t.category)).size, 5);
    assert.ok(next.recommendations.every(t => !excluded.includes(t.id)));
  });

  it("rejects empty entries in recommendation exclusions", () => {
    const result = runCli(["recommend", "--exclude-ids=qk-norm,", "--exclude-ids=muon-optimizer"]);
    assert.equal(result.status, 1);
    assert.match(result.stderr, /exclude_ids.*empty/);
  });

  it("passes canonical scale and backend to check-stack", () => {
    const result = runCliJson<{ scale_warnings: { id: string; requested_scale: string }[]; resolved_aliases: Record<string, string> }>([
      "check-stack", "muon-optimizer,multi-token-prediction", "--scale=tiny", "--backend=L4", "--json",
    ]);
    assert.deepEqual(result.resolved_aliases, { backend: "L4 -> cuda-ampere-ada", scale: "tiny -> tiny-speedrun" });
    assert.deepEqual(result.scale_warnings.map(w => [w.id, w.requested_scale]), [["multi-token-prediction", "tiny-speedrun"]]);
  });

  it("reports invalid filter values without treating them as portable or unfiltered", () => {
    for (const [args, expected] of [
      [["search", "--backend=banana-gpu"], /Unknown backend.*cuda-ampere-ada/],
      [["recommend", "--budget-mode=invalid"], /balanced, wall-clock, isoflop/],
      [["recommend", "--exclude-blast-radius=local-module,invalid"], /Unknown exclude_blast_radius/],
      [["recommend", "--scale=small"], /tiny-speedrun \(<500M\).*frontier \(100B\+\)/],
      [["check-stack", "muon-optimizer", "--scale=small"], /Unknown scale/],
      [["search", "--step-overhead=fast"], /Unknown step_overhead/],
    ] as const) {
      const result = runCli([...args]);
      assert.equal(result.status, 1);
      assert.match(result.stderr, expected);
    }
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
