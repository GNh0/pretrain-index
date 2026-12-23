import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { basename, dirname, relative, resolve, sep } from "node:path";
import YAML from "yaml";
import { markdownFence } from "./markdown.ts";
import {
  createSchemas,
  loadTaxonomy,
  ROOT_DIR,
  type LabDocFrontmatter,
  type LabFrontmatter,
  type OpenProblemFrontmatter,
  type PlaybookFrontmatter,
  type RecipeFrontmatter,
  type TechniqueFrontmatter,
} from "./schema.ts";

export interface ParsedEntry<T> {
  filePath: string;
  relPath: string;
  meta: T;
  body: string;
}

export interface ParseError {
  file: string;
  severity: "error" | "warning";
  field?: string;
  message: string;
}

export interface Corpus {
  techniques: ParsedEntry<TechniqueFrontmatter>[];
  recipes: ParsedEntry<RecipeFrontmatter>[];
  playbooks: ParsedEntry<PlaybookFrontmatter>[];
  openProblems: ParsedEntry<OpenProblemFrontmatter>[];
  labs: ParsedEntry<LabFrontmatter>[];
  labDocs: ParsedEntry<LabDocFrontmatter>[];
  errors: ParseError[];
}

function walkMarkdown(dir: string): string[] {
  if (!existsSync(dir)) return [];
  const files: string[] = [];
  for (const entry of readdirSync(dir)) {
    if (entry.startsWith(".") || entry === "README.md") continue;
    const full = resolve(dir, entry);
    const st = statSync(full);
    if (st.isDirectory()) {
      files.push(...walkMarkdown(full));
    } else if (entry.endsWith(".md")) {
      files.push(full);
    }
  }
  return files.sort();
}

export function splitFrontmatter(raw: string): { yamlRaw: string; body: string } | null {
  const match = raw.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?([\s\S]*)$/);
  if (!match) return null;
  return { yamlRaw: match[1], body: match[2].trim() };
}

export function loadCorpus(rootDir: string = ROOT_DIR): Corpus {
  const taxonomy = loadTaxonomy();
  const schemas = createSchemas(taxonomy);
  const errors: ParseError[] = [];

  const techniques: ParsedEntry<TechniqueFrontmatter>[] = [];
  const recipes: ParsedEntry<RecipeFrontmatter>[] = [];
  const playbooks: ParsedEntry<PlaybookFrontmatter>[] = [];
  const openProblems: ParsedEntry<OpenProblemFrontmatter>[] = [];
  const labs: ParsedEntry<LabFrontmatter>[] = [];
  const labDocs: ParsedEntry<LabDocFrontmatter>[] = [];

  function parseCollection<T>(
    subdir: string,
    schema: { safeParse: (data: unknown) => { success: boolean; data?: T; error?: { issues: Array<{ path: (string | number)[]; message: string }> } } },
    out: ParsedEntry<T>[],
    checkCategoryDir = false,
  ) {
    const dir = resolve(rootDir, subdir);
    for (const filePath of walkMarkdown(dir)) {
      const relPath = relative(rootDir, filePath).replaceAll(sep, "/");
      const raw = readFileSync(filePath, "utf8");
      const split = splitFrontmatter(raw);
      if (!split) {
        errors.push({ file: relPath, severity: "error", message: "missing YAML frontmatter delimited by ---" });
        continue;
      }

      let parsedYaml: unknown;
      try {
        parsedYaml = YAML.parse(split.yamlRaw);
      } catch (err) {
        errors.push({
          file: relPath,
          severity: "error",
          message: `YAML syntax error: ${err instanceof Error ? err.message : String(err)}`,
        });
        continue;
      }

      const result = schema.safeParse(parsedYaml);
      if (!result.success || !result.data) {
        for (const issue of result.error?.issues ?? []) {
          errors.push({
            file: relPath,
            severity: "error",
            field: issue.path.join(".") || "(root)",
            message: issue.message,
          });
        }
        continue;
      }

      const meta = result.data as T & { id: string; category?: string };
      const fileSlug = basename(filePath, ".md");
      if (meta.id !== fileSlug) {
        errors.push({
          file: relPath,
          severity: "error",
          field: "id",
          message: `frontmatter id "${meta.id}" must match filename "${fileSlug}.md"`,
        });
      }

      if (checkCategoryDir && meta.category) {
        const parentDir = basename(dirname(filePath));
        if (parentDir !== meta.category) {
          errors.push({
            file: relPath,
            severity: "error",
            field: "category",
            message: `frontmatter category "${meta.category}" must match directory "techniques/${parentDir}/"`,
          });
        }
      }

      if (split.body.length < 40) {
        errors.push({
          file: relPath,
          severity: "warning",
          field: "body",
          message: "Markdown body is unusually short (<40 chars); add mechanism or guidance",
        });
      }

      out.push({ filePath, relPath, meta: result.data, body: split.body });
    }
  }

  parseCollection("techniques", schemas.TechniqueFrontmatterSchema, techniques, true);
  parseCollection("recipes", schemas.RecipeFrontmatterSchema, recipes, false);
  parseCollection("playbooks", schemas.PlaybookFrontmatterSchema, playbooks, false);
  parseCollection("open-problems", schemas.OpenProblemFrontmatterSchema, openProblems, false);

  // Per-lab directory folders: labs/<lab-id>/README.md + optional sub-dossiers (hardware.md, models/*.md, ops.md, etc.)
  const labsRoot = resolve(rootDir, "labs");
  if (existsSync(labsRoot)) {
    const parseOne = <T>(
      filePath: string,
      schema: { safeParse: (data: unknown) => { success: boolean; data?: T; error?: { issues: Array<{ path: (string | number)[]; message: string }> } } },
    ): { relPath: string; meta: T; body: string } | null => {
      const relPath = relative(rootDir, filePath).replaceAll(sep, "/");
      const raw = readFileSync(filePath, "utf8");
      const split = splitFrontmatter(raw);
      if (!split) {
        errors.push({ file: relPath, severity: "error", message: "missing YAML frontmatter delimited by ---" });
        return null;
      }
      let parsedYaml: unknown;
      try {
        parsedYaml = YAML.parse(split.yamlRaw);
      } catch (err) {
        errors.push({
          file: relPath,
          severity: "error",
          message: `YAML syntax error: ${err instanceof Error ? err.message : String(err)}`,
        });
        return null;
      }
      const result = schema.safeParse(parsedYaml);
      if (!result.success || !result.data) {
        for (const issue of result.error?.issues ?? []) {
          errors.push({
            file: relPath,
            severity: "error",
            field: issue.path.join(".") || "(root)",
            message: issue.message,
          });
        }
        return null;
      }
      if (split.body.length < 40) {
        errors.push({
          file: relPath,
          severity: "warning",
          field: "body",
          message: "Markdown body is unusually short (<40 chars); add technical context",
        });
      }
      return { relPath, meta: result.data, body: split.body };
    };

    for (const entry of readdirSync(labsRoot).sort()) {
      if (entry.startsWith(".") || entry === "README.md") continue;
      const full = resolve(labsRoot, entry);
      const st = statSync(full);
      if (!st.isDirectory()) {
        errors.push({
          file: relative(rootDir, full),
          severity: "error",
          message: `labs/ uses per-lab subdirectories (labs/<lab-id>/README.md); move "${entry}" into its own folder`,
        });
        continue;
      }
      const readmePath = resolve(full, "README.md");
      if (!existsSync(readmePath)) {
        errors.push({
          file: `labs/${entry}/`,
          severity: "error",
          message: `lab folder "labs/${entry}/" must contain a README.md dossier`,
        });
        continue;
      }
      const parsedLab = parseOne(readmePath, schemas.LabFrontmatterSchema);
      if (parsedLab) {
        if (parsedLab.meta.id !== entry) {
          errors.push({
            file: parsedLab.relPath,
            severity: "error",
            field: "id",
            message: `frontmatter id "${parsedLab.meta.id}" must match directory "labs/${entry}/"`,
          });
        }
        labs.push({ filePath: readmePath, ...parsedLab });
      }

      // Optional sub-dossiers inside labs/<lab-id>/ (e.g. hardware.md, ops.md, models/<slug>.md)
      for (const subPath of walkMarkdown(full)) {
        const parsedDoc = parseOne(subPath, schemas.LabDocFrontmatterSchema);
        if (!parsedDoc) continue;
        const fileSlug = basename(subPath, ".md");
        if (parsedDoc.meta.id !== fileSlug) {
          errors.push({
            file: parsedDoc.relPath,
            severity: "error",
            field: "id",
            message: `frontmatter id "${parsedDoc.meta.id}" must match filename "${fileSlug}.md"`,
          });
        }
        if (parsedDoc.meta.lab !== entry) {
          errors.push({
            file: parsedDoc.relPath,
            severity: "error",
            field: "lab",
            message: `frontmatter lab "${parsedDoc.meta.lab}" must match directory "labs/${entry}/"`,
          });
        }
        labDocs.push({ filePath: subPath, ...parsedDoc });
      }
    }
  }

  return { techniques, recipes, playbooks, openProblems, labs, labDocs, errors };
}

export function validateCorpus(rootDir: string = ROOT_DIR): { corpus: Corpus; errors: ParseError[]; warnings: ParseError[] } {
  const corpus = loadCorpus(rootDir);
  const issues: ParseError[] = [...corpus.errors];

  // 1. Unique IDs across techniques
  const techMap = new Map<string, ParsedEntry<TechniqueFrontmatter>>();
  for (const t of corpus.techniques) {
    if (techMap.has(t.meta.id)) {
      issues.push({
        file: t.relPath,
        severity: "error",
        field: "id",
        message: `duplicate technique id "${t.meta.id}" (already defined in ${techMap.get(t.meta.id)?.relPath})`,
      });
    } else {
      techMap.set(t.meta.id, t);
    }
  }

  // 2. Lite-graph edge integrity
  for (const t of corpus.techniques) {
    const { requires, synergizes_with, conflicts_with, evolved_from } = t.meta.edges;
    const allTargets: Array<[string, string[]]> = [
      ["edges.requires", requires],
      ["edges.synergizes_with", synergizes_with],
      ["edges.conflicts_with", conflicts_with],
      ["edges.evolved_from", evolved_from],
    ];
    for (const [field, targets] of allTargets) {
      for (const dst of targets) {
        if (dst === t.meta.id) {
          issues.push({ file: t.relPath, severity: "error", field, message: `self-referential edge to "${dst}"` });
        } else if (!techMap.has(dst)) {
          issues.push({ file: t.relPath, severity: "error", field, message: `target technique "${dst}" does not exist` });
        }
      }
    }

    // Contradiction check: cannot both require/synergize and conflict with the same technique
    const conflictSet = new Set(conflicts_with);
    for (const dst of [...requires, ...synergizes_with]) {
      if (conflictSet.has(dst)) {
        issues.push({
          file: t.relPath,
          severity: "error",
          field: "edges",
          message: `contradictory edges: "${dst}" is listed in conflicts_with AND requires/synergizes_with`,
        });
      }
    }

    // Provenance hygiene: T1/T2 should have at least one observation or source
    if ((t.meta.evidence_tier === "T1_replicated_ablation" || t.meta.evidence_tier === "T2_single_ablation") && t.meta.observations.length === 0) {
      issues.push({
        file: t.relPath,
        severity: "warning",
        field: "observations",
        message: `evidence_tier is ${t.meta.evidence_tier} but no quantitative observations are recorded`,
      });
    }
  }

  // 3. Recipe, Playbook, Open Problem, and Lab references
  const recipeSet = new Set(corpus.recipes.map((r) => r.meta.id));
  for (const r of corpus.recipes) {
    for (const tid of r.meta.techniques) {
      if (!techMap.has(tid)) {
        issues.push({ file: r.relPath, severity: "error", field: "techniques", message: `unknown technique "${tid}"` });
      }
    }
  }
  for (const p of corpus.playbooks) {
    for (const tid of p.meta.techniques) {
      if (!techMap.has(tid)) {
        issues.push({ file: p.relPath, severity: "error", field: "techniques", message: `unknown technique "${tid}"` });
      }
    }
  }
  for (const op of corpus.openProblems) {
    for (const tid of op.meta.related_techniques) {
      if (!techMap.has(tid)) {
        issues.push({ file: op.relPath, severity: "error", field: "related_techniques", message: `unknown technique "${tid}"` });
      }
    }
  }
  const labSeen = new Set<string>();
  for (const lab of corpus.labs) {
    if (labSeen.has(lab.meta.id)) {
      issues.push({ file: lab.relPath, severity: "error", field: "id", message: `duplicate lab id "${lab.meta.id}"` });
    }
    labSeen.add(lab.meta.id);
    for (const tid of lab.meta.signature_techniques) {
      if (!techMap.has(tid)) {
        issues.push({
          file: lab.relPath,
          severity: "error",
          field: "signature_techniques",
          message: `unknown technique "${tid}"`,
        });
      }
    }
    for (const rid of lab.meta.recipes) {
      if (!recipeSet.has(rid)) {
        issues.push({
          file: lab.relPath,
          severity: "error",
          field: "recipes",
          message: `unknown recipe "${rid}"`,
        });
      }
    }
  }

  const labDocSeen = new Set<string>();
  for (const doc of corpus.labDocs) {
    const key = `${doc.meta.lab}/${doc.meta.id}`;
    if (labDocSeen.has(key)) {
      issues.push({ file: doc.relPath, severity: "error", field: "id", message: `duplicate lab sub-doc "${key}"` });
    }
    labDocSeen.add(key);
    if (!labSeen.has(doc.meta.lab)) {
      issues.push({ file: doc.relPath, severity: "error", field: "lab", message: `unknown parent lab "${doc.meta.lab}"` });
    }
    for (const tid of doc.meta.techniques) {
      if (!techMap.has(tid)) {
        issues.push({ file: doc.relPath, severity: "error", field: "techniques", message: `unknown technique "${tid}"` });
      }
    }
  }

  // 4. Near-duplicate slug/name warning
  const tokenSets = corpus.techniques.map((t) => ({
    t,
    tokens: new Set(
      `${t.meta.id} ${t.meta.name}`
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, " ")
        .split(" ")
        .filter((w) => w.length > 2),
    ),
  }));
  for (let i = 0; i < tokenSets.length; i++) {
    for (let j = i + 1; j < tokenSets.length; j++) {
      const a = tokenSets[i];
      const b = tokenSets[j];
      const inter = [...a.tokens].filter((w) => b.tokens.has(w)).length;
      const union = new Set([...a.tokens, ...b.tokens]).size;
      if (union > 0 && inter / union >= 0.75) {
        issues.push({
          file: b.t.relPath,
          severity: "warning",
          field: "name",
          message: `high name/slug overlap with "${a.t.meta.id}" (${Math.round((inter / union) * 100)}%); confirm these are distinct techniques`,
        });
      }
    }
  }

  // 5. Markdown & GitHub MathJax hygiene lint across all entries
  const FORBIDDEN_MATH_MACROS =
    /\\(operatorname|DeclareMathOperator|bm|nicefrac|triangleq|newcommand|renewcommand|def|color|textcolor|htmlClass|style)\b/;
  const allMarkdownEntries: Array<{ relPath: string; body: string }> = [
    ...corpus.techniques,
    ...corpus.recipes,
    ...corpus.playbooks,
    ...corpus.openProblems,
    ...corpus.labs,
    ...corpus.labDocs,
  ];
  for (const entry of allMarkdownEntries) {
    const lines = entry.body.split(/\r?\n/);
    let fence = "";
    let inDisplayMath = false;
    for (let idx = 0; idx < lines.length; idx++) {
      const line = lines[idx];
      const ln = idx + 1;
      const previousFence = fence;
      fence = markdownFence(line, fence);
      if (previousFence || fence) continue;

      const noCode = line.replace(/`[^`]*`/g, "");
      if (noCode.trim() === "$$") {
        if (/^\s+\$\$/.test(line)) {
          issues.push({
            file: entry.relPath,
            severity: "error",
            field: `body:L${ln}`,
            message: "indented $$ display math inside lists fails to render on GitHub GFM; use un-indented $$ or inline $...$",
          });
        }
        inDisplayMath = !inDisplayMath;
        continue;
      }
      if (/^\s*\$\$.+\$\$\s*$/.test(noCode)) {
        issues.push({
          file: entry.relPath,
          severity: "error",
          field: `body:L${ln}`,
          message: "single-line $$...$$ display math breaks on GitHub GFM; place $$ delimiters on their own lines with blank lines before/after",
        });
      }

      // Check forbidden MathJax macros in display math or inline math
      const mathSegments: string[] = inDisplayMath ? [noCode] : [...noCode.matchAll(/(?<!\\)\$([^$\n]+?)(?<!\\)\$/g)].map((m) => m[1]);
      for (const seg of mathSegments) {
        const bad = seg.match(FORBIDDEN_MATH_MACROS);
        if (bad) {
          issues.push({
            file: entry.relPath,
            severity: "error",
            field: `body:L${ln}`,
            message: `LaTeX macro "\\${bad[1]}" is disallowed or unsupported in GitHub MathJax (use \\mathrm, \\mathbf, :=, etc.)`,
          });
        }
      }

      // Check unescaped | inside backticks or math on Markdown table rows (splits table columns on GitHub GFM)
      if (!inDisplayMath && line.trim().startsWith("|") && line.trim().endsWith("|")) {
        for (const cm of line.matchAll(/`([^`]+)`/g)) {
          if (/(?<!\\)\|/.test(cm[1])) {
            issues.push({
              file: entry.relPath,
              severity: "error",
              field: `body:L${ln}`,
              message: `unescaped "|" inside backticks (${cm[0]}) splits GitHub Markdown table columns; use Unicode ‖ or escape \\|`,
            });
          }
        }
      }
    }
    if (fence) {
      issues.push({ file: entry.relPath, severity: "error", field: "body", message: `unclosed fenced code block (${fence})` });
    }
    if (inDisplayMath) {
      issues.push({ file: entry.relPath, severity: "error", field: "body", message: "unclosed display math block ($$)" });
    }
  }

  return {
    corpus,
    errors: issues.filter((i) => i.severity === "error"),
    warnings: issues.filter((i) => i.severity === "warning"),
  };
}
