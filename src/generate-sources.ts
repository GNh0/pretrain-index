import { writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { validateCorpus } from "./parser.ts";
import { ROOT_DIR } from "./schema.ts";

function canonicalizeUrl(raw: string): string {
  try {
    const u = new URL(raw);
    u.hash = "";
    const arxivMatch = u.pathname.match(/^\/(?:abs|pdf)\/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?$/);
    if (u.hostname.endsWith("arxiv.org") && arxivMatch) {
      return `https://arxiv.org/abs/${arxivMatch[1]}`;
    }
    return u.toString().replace(/\/$/, "");
  } catch {
    return raw.trim();
  }
}

function escapeMd(text: string): string {
  return text.replace(/\|/g, "\\|").replace(/\s+/g, " ").trim();
}

export function generateSourcesMarkdown(rootDir: string = ROOT_DIR): { totalSources: number; outputPath: string } {
  const { corpus, errors } = validateCorpus(rootDir);
  if (errors.length > 0) {
    throw new Error(`Refusing to generate SOURCES.md: ${errors.length} validation error(s).`);
  }

  const byUrl = new Map<
    string,
    {
      url: string;
      title: string;
      fromObservation: boolean;
      kind: string;
      host: string;
      techniques: Map<string, string>;
      recipes: Map<string, string>;
      labs: Map<string, string>;
    }
  >();

  const register = (
    rawUrl: string,
    title: string,
    kind: string,
    ref: { type: "technique" | "recipe" | "lab"; id: string; relPath: string },
    fromObservation = false,
  ) => {
    const url = canonicalizeUrl(rawUrl);
    let host = "external";
    try {
      host = new URL(url).hostname.replace(/^www\./, "");
    } catch {
      // keep fallback
    }
    let entry = byUrl.get(url);
    if (!entry) {
      entry = {
        url,
        title: title.trim(),
        fromObservation,
        kind,
        host,
        techniques: new Map(),
        recipes: new Map(),
        labs: new Map(),
      };
      byUrl.set(url, entry);
    } else if (entry.fromObservation && !fromObservation) {
      // Observation labels are a fallback until a source declares its title.
      entry.title = title.trim();
      entry.kind = kind;
      entry.fromObservation = false;
    } else if (entry.fromObservation === fromObservation && title.trim().length > entry.title.length) {
      entry.title = title.trim();
    }
    if (ref.type === "technique") entry.techniques.set(ref.id, ref.relPath);
    else if (ref.type === "recipe") entry.recipes.set(ref.id, ref.relPath);
    else entry.labs.set(ref.id, ref.relPath);
  };

  for (const t of corpus.techniques) {
    for (const s of t.meta.sources) {
      register(s.url, s.title, s.kind, { type: "technique", id: t.meta.id, relPath: t.relPath });
    }
    for (const o of t.meta.observations) {
      register(o.source_url, o.source_label, "paper", { type: "technique", id: t.meta.id, relPath: t.relPath }, true);
    }
  }

  for (const r of corpus.recipes) {
    for (const s of r.meta.sources) {
      register(s.url, s.title, s.kind, { type: "recipe", id: r.meta.id, relPath: r.relPath });
    }
  }

  for (const l of corpus.labs) {
    for (const s of l.meta.sources) {
      register(s.url, s.title, s.kind, { type: "lab", id: l.meta.id, relPath: l.relPath });
    }
  }

  for (const d of corpus.labDocs) {
    for (const s of d.meta.sources) {
      register(s.url, s.title, s.kind, { type: "lab", id: `${d.meta.lab}/${d.meta.id}`, relPath: d.relPath });
    }
  }

  const entries = [...byUrl.values()].sort(
    (a, b) =>
      b.techniques.size + b.recipes.size + b.labs.size - (a.techniques.size + a.recipes.size + a.labs.size) ||
      a.host.localeCompare(b.host) ||
      a.title.localeCompare(b.title) ||
      a.url.localeCompare(b.url),
  );

  const hostCounts = new Map<string, number>();
  for (const e of entries) {
    hostCounts.set(e.host, (hostCounts.get(e.host) ?? 0) + 1);
  }
  const sortedHosts = [...hostCounts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));

  const lines: string[] = [
    "# Primary Sources & Bibliography",
    "",
    "> Auto-generated from verified YAML frontmatter across `techniques/`, `recipes/`, and `labs/` via `npm run generate:sources`. Do not hand-edit this file directly — update the underlying technique, recipe, or lab entry instead.",
    "",
    "Every technique and empirical observation in `pretrain-index` is grounded in publicly accessible primary literature (peer-reviewed papers, arXiv preprints, frontier technical reports, and open-source training repositories). Each quantitative claim in `observations[]` is schema-enforced to include a `source_url` and specific `locator` (`Table`, `Section`, `Fig.`, or `PR`), alongside an explicit epistemic tier (`T1`–`T5`).",
    "",
    "- **Browse interactively:** [pretrainindex.org/#sources](https://pretrainindex.org/#sources) or `GET /api/v1/sources`",
    "- **Spotted a broken link, wrong locator, or stale claim?** Open a [Citation Audit issue](.github/ISSUE_TEMPLATE/broken-citation.md) or submit a PR.",
    "",
    "## Source Breakdown by Host",
    "",
    "| Host | Canonical Sources |",
    "|---|---:|",
    ...sortedHosts.map(([host, count]) => `| \`${host}\` | ${count} |`),
    `| **Total** | **${entries.length}** |`,
    "",
    `## All ${entries.length} Canonical Sources`,
    "",
    "| Source | Kind | Cited In |",
    "|---|---|---|",
  ];

  for (const e of entries) {
    const techLinks = [...e.techniques.entries()]
      .sort((a, b) => a[0].localeCompare(b[0]))
      .map(([id, p]) => `[\`${id}\`](${p})`);
    const recipeLinks = [...e.recipes.entries()]
      .sort((a, b) => a[0].localeCompare(b[0]))
      .map(([id, p]) => `[\`${id}\`](${p})`);
    const labLinks = [...e.labs.entries()]
      .sort((a, b) => a[0].localeCompare(b[0]))
      .map(([id, p]) => `[\`lab:${id}\`](${p})`);
    const citedIn = [...techLinks, ...recipeLinks, ...labLinks].join(", ");
    lines.push(`| [${escapeMd(e.title)}](${e.url}) | \`${e.kind}\` | ${citedIn} |`);
  }

  lines.push("");
  const outputPath = resolve(rootDir, "SOURCES.md");
  writeFileSync(outputPath, lines.join("\n"));
  return { totalSources: entries.length, outputPath };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { totalSources, outputPath } = generateSourcesMarkdown();
  console.log(`Generated ${outputPath} with ${totalSources} canonical sources.`);
}
