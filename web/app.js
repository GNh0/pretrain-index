import { TechniqueIndex } from "./search-scoring.js";

// Zero-framework vanilla ES module workbench for pretrain-index

const state = {
  manifest: null,
  allTechniques: [],
  techniques: [],
  techDetails: new Map(),
  recipes: [],
  labs: [],
  labBodies: new Map(),
  activeLabHw: "",
  playbooks: [],
  problems: [],
  sources: [],
  activeSourceHost: "",
  stackIds: new Set(),
  activeView: "techniques",
  selectedId: null,
};

async function fetchStaticOrApi(staticUrl, apiUrl) {
  try {
    const res = await fetch(staticUrl);
    if (res.ok && (res.headers.get("content-type") || "").includes("application/json")) {
      return await res.json();
    }
  } catch {
    // Fall back to dynamic API (e.g. local Node dev server)
  }
  const fallback = await fetch(apiUrl);
  if (!fallback.ok) return null;
  return await fallback.json();
}

const ORIGIN = typeof window !== "undefined" ? window.location.origin : "http://127.0.0.1:4174";

const COMMANDS = {
  mcp: { prompt: "MCP", code: `${ORIGIN}/mcp` },
  cli: { prompt: "$", code: 'npm run cli -- search "logit explosion" --scale frontier' },
  api: { prompt: "$", code: `curl -s "${ORIGIN}/api/v1/techniques?scale=frontier&axis=stability" | jq` },
  jsonl: { prompt: "$", code: `curl -s ${ORIGIN}/api/v1/index.jsonl | head -n 5` },
  graph: { prompt: "$", code: `curl -s "${ORIGIN}/api/v1/graph/check?ids=muon-optimizer,qk-norm,fp8-blockwise-training" | jq` },
  contribute: { prompt: "$", code: "cp templates/technique.md techniques/optimizers/my-method.md && npm run check" },
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => [...document.querySelectorAll(sel)];

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null) node.setAttribute(k, String(v));
  }
  for (const child of Array.isArray(children) ? children : [children]) {
    if (child == null) continue;
    node.append(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

// --- Theme Switch (follows modern-web-guidance dark-mode-toggle) ---
function initTheme() {
  const meta = $('meta[name="color-scheme"]');
  const buttons = $$(".switch button[data-theme]");

  function applyTheme(mode, persist = true) {
    const val = mode === "light" || mode === "dark" ? mode : "light dark";
    meta.content = val;
    if (persist) {
      try {
        if (mode === "system") localStorage.removeItem("color-scheme");
        else localStorage.setItem("color-scheme", mode);
      } catch {}
    }
    for (const b of buttons) {
      b.setAttribute("aria-pressed", String(b.dataset.theme === mode));
    }
  }

  let initial = "system";
  try {
    const stored = localStorage.getItem("color-scheme");
    if (stored === "light" || stored === "dark") initial = stored;
  } catch {}
  applyTheme(initial, false);

  for (const b of buttons) {
    b.addEventListener("click", () => applyTheme(b.dataset.theme, true));
  }

  window.addEventListener("storage", (ev) => {
    if (ev.key === "color-scheme") {
      applyTheme(ev.newValue === "light" || ev.newValue === "dark" ? ev.newValue : "system", false);
    }
  });
}

// --- Command Dock ---
function initDock() {
  const buttons = $$(".dock-tabs button[data-cmd]");
  const promptEl = $("#cmd-prompt");
  const codeEl = $("#cmd-code");
  const copyBtn = $("#copy-cmd");

  const defaultBtn = buttons[0];
  if (defaultBtn && COMMANDS[defaultBtn.dataset.cmd]) {
    promptEl.textContent = COMMANDS[defaultBtn.dataset.cmd].prompt;
    codeEl.textContent = COMMANDS[defaultBtn.dataset.cmd].code;
  }

  for (const b of buttons) {
    b.addEventListener("click", () => {
      const cfg = COMMANDS[b.dataset.cmd];
      if (!cfg) return;
      promptEl.textContent = cfg.prompt;
      codeEl.textContent = cfg.code;
      for (const other of buttons) other.setAttribute("aria-pressed", String(other === b));
    });
  }

  copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(codeEl.textContent);
      copyBtn.textContent = "Copied";
      setTimeout(() => {
        copyBtn.textContent = "Copy";
      }, 1200);
    } catch {}
  });
}

// --- View Tabs ---
function switchView(view) {
  const views = ["techniques", "stack", "recipes", "labs", "playbooks", "problems", "sources"];
  if (!views.includes(view)) return;
  state.activeView = view;
  for (const v of views) {
    const tab = $(`#tab-${v}`);
    const panel = $(`#panel-${v}`);
    const active = v === view;
    tab.setAttribute("aria-selected", String(active));
    panel.hidden = !active;
  }
}

function initTabs() {
  for (const btn of $$(".view-tabs [role='tab']")) {
    btn.addEventListener("click", () => {
      switchView(btn.dataset.view);
      if (btn.dataset.view === "techniques") history.replaceState(null, "", "#workbench");
      else history.replaceState(null, "", `#${btn.dataset.view}`);
    });
  }
  for (const link of $$("header nav a[data-nav]")) {
    link.addEventListener("click", (e) => {
      e.preventDefault();
      switchView(link.dataset.nav);
      history.replaceState(null, "", link.getAttribute("href"));
    });
  }
  const initialHash = window.location.hash.replace(/^#/, "");
  if (["stack", "recipes", "labs", "playbooks", "problems", "sources"].includes(initialHash)) {
    switchView(initialHash);
  }
}

// --- Safe Markdown + KaTeX-to-DOM Renderer (no untrusted innerHTML XSS sinks) ---
function renderMathNode(tex, displayMode) {
  const wrapper = el(displayMode ? "div" : "span", { class: displayMode ? "math-display" : "math-inline" });
  if (typeof window !== "undefined" && window.katex && typeof window.katex.render === "function") {
    try {
      window.katex.render(tex, wrapper, { displayMode, throwOnError: false, strict: "ignore" });
      return wrapper;
    } catch {}
  }
  wrapper.append(el("code", { text: tex }));
  return wrapper;
}

function renderMarkdownSafe(md) {
  const frag = document.createDocumentFragment();
  const lines = md.split(/\r?\n/);
  let i = 0;

  function appendInline(parent, text) {
    const tokenRe = /(`[^`]+`|\$\$[^$\n]+\$\$|(?<!\\)\$[^$\n]+?(?<!\\)\$|\[[^\]]+\]\((?:https?:\/\/|\/|#)[^)\s]+\)|\*\*[^*]+\*\*|\*[^*\n]+\*)/g;
    let lastIdx = 0;
    for (const m of text.matchAll(tokenRe)) {
      if (m.index > lastIdx) {
        parent.append(document.createTextNode(text.slice(lastIdx, m.index).replace(/\\\$/g, "$")));
      }
      const part = m[0];
      if (part.startsWith("`") && part.endsWith("`")) {
        parent.append(el("code", { text: part.slice(1, -1) }));
      } else if (part.startsWith("$$") && part.endsWith("$$")) {
        parent.append(renderMathNode(part.slice(2, -2).trim(), true));
      } else if (part.startsWith("$") && part.endsWith("$")) {
        parent.append(renderMathNode(part.slice(1, -1), false));
      } else if (part.startsWith("[")) {
        const lm = part.match(/^\[([^\]]+)\]\(([^)]+)\)$/);
        if (lm) {
          const href = lm[2];
          const external = href.startsWith("http://") || href.startsWith("https://");
          parent.append(
            el("a", {
              href,
              class: "blue",
              ...(external ? { target: "_blank", rel: "noopener noreferrer" } : {}),
              text: lm[1],
            }),
          );
        } else {
          parent.append(document.createTextNode(part));
        }
      } else if (part.startsWith("**") && part.endsWith("**")) {
        const strong = el("strong");
        appendInline(strong, part.slice(2, -2));
        parent.append(strong);
      } else if (part.startsWith("*") && part.endsWith("*") && part.length > 2) {
        const em = el("em");
        appendInline(em, part.slice(1, -1));
        parent.append(em);
      }
      lastIdx = m.index + part.length;
    }
    if (lastIdx < text.length) {
      parent.append(document.createTextNode(text.slice(lastIdx).replace(/\\\$/g, "$")));
    }
  }

  while (i < lines.length) {
    const line = lines[i];
    if (line.startsWith("```")) {
      const codeLines = [];
      i++;
      while (i < lines.length && !lines[i].startsWith("```")) {
        codeLines.push(lines[i]);
        i++;
      }
      i++;
      frag.append(el("pre", {}, el("code", { text: codeLines.join("\n") })));
      continue;
    }
    if (line.trim() === "$$") {
      const mathLines = [];
      i++;
      while (i < lines.length && lines[i].trim() !== "$$") {
        mathLines.push(lines[i]);
        i++;
      }
      i++;
      frag.append(renderMathNode(mathLines.join("\n").trim(), true));
      continue;
    }
    if (/^\$\$[^$]+\$\$$/.test(line.trim())) {
      frag.append(renderMathNode(line.trim().slice(2, -2).trim(), true));
      i++;
      continue;
    }
    if (line.startsWith("## ")) {
      const h = el("h2");
      appendInline(h, line.slice(3).trim());
      frag.append(h);
      i++;
      continue;
    }
    if (line.startsWith("### ")) {
      const h = el("h3");
      appendInline(h, line.slice(4).trim());
      frag.append(h);
      i++;
      continue;
    }
    if (line.startsWith("#### ")) {
      const h = el("h4");
      appendInline(h, line.slice(5).trim());
      frag.append(h);
      i++;
      continue;
    }
    if (line.startsWith("> ")) {
      const bq = el("blockquote");
      const bqLines = [];
      while (i < lines.length && lines[i].startsWith("> ")) {
        bqLines.push(lines[i].slice(2));
        i++;
      }
      appendInline(bq, bqLines.join(" "));
      frag.append(bq);
      continue;
    }
    if (/^[-*]\s+/.test(line)) {
      const ul = el("ul");
      while (i < lines.length && /^[-*]\s+/.test(lines[i])) {
        const li = el("li");
        appendInline(li, lines[i].replace(/^[-*]\s+/, ""));
        ul.append(li);
        i++;
      }
      frag.append(ul);
      continue;
    }
    if (/^\d+\.\s+/.test(line)) {
      const ol = el("ol");
      while (i < lines.length && /^\d+\.\s+/.test(lines[i])) {
        const li = el("li");
        appendInline(li, lines[i].replace(/^\d+\.\s+/, ""));
        ol.append(li);
        i++;
      }
      frag.append(ol);
      continue;
    }
    if (line.trim().startsWith("|") && i + 1 < lines.length && /^\|[\s:-]+\|/.test(lines[i + 1].trim())) {
      const parseCells = (row) =>
        row
          .trim()
          .replace(/^\|/, "")
          .replace(/\|$/, "")
          .split("|")
          .map((c) => c.trim());
      const headers = parseCells(line);
      i += 2;
      const tbl = el("table", { class: "prose-table" });
      const thead = el("thead");
      const htr = el("tr");
      for (const h of headers) {
        const th = el("th");
        appendInline(th, h);
        htr.append(th);
      }
      thead.append(htr);
      tbl.append(thead);
      const tbody = el("tbody");
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        const cells = parseCells(lines[i]);
        const tr = el("tr");
        for (const c of cells) {
          const td = el("td");
          appendInline(td, c);
          tr.append(td);
        }
        tbody.append(tr);
        i++;
      }
      tbl.append(tbody);
      frag.append(el("div", { class: "prose-table-wrap" }, tbl));
      continue;
    }
    if (line.trim() === "") {
      i++;
      continue;
    }
    const p = el("p");
    appendInline(p, line);
    frag.append(p);
    i++;
  }
  return frag;
}

// --- Meters ---
function renderMeter(containerId, valId, count, total) {
  const box = $(`#${containerId}`);
  const out = $(`#${valId}`);
  box.textContent = "";
  const segs = 12;
  const filled = total > 0 ? Math.round((count / total) * segs) : 0;
  for (let i = 0; i < segs; i++) {
    box.append(el("i", { class: i < filled ? "on" : "" }));
  }
  out.textContent = String(count);
}

function tierBadgeClass(tier) {
  if (tier.startsWith("T1") || tier.startsWith("T2")) return "badge badge-blue";
  if (tier.startsWith("T3") || tier.startsWith("T4")) return "badge badge-warm";
  return "badge badge-rust";
}

function verdictBadgeClass(verdict) {
  if (verdict === "scales-up") return "badge badge-blue";
  if (verdict === "small-scale-only") return "badge badge-rust";
  return "badge badge-warm";
}

function edgeTone(rel) {
  if (rel === "conflicts_with") return "rust";
  if (rel === "requires") return "warm";
  return "blue";
}

// --- Stack Tray ---
function renderStackTray() {
  const tray = $("#stack-tray");
  const btn = $("#run-stack-btn");
  tray.textContent = "";
  if (state.stackIds.size === 0) {
    tray.append(el("span", { class: "muted-note", text: 'Click "+ stack" on any technique to test conflicts & prerequisites.' }));
    btn.disabled = true;
    return;
  }
  btn.disabled = false;
  for (const id of state.stackIds) {
    tray.append(
      el("span", { class: "pill" }, [
        id,
        el("button", {
          type: "button",
          text: "×",
          "aria-label": `Remove ${id}`,
          onclick: () => {
            state.stackIds.delete(id);
            renderStackTray();
            renderTable(state.techniques);
          },
        }),
      ]),
    );
  }
}

// Keep the initial card snapshot compact. Fetch the full-text fields only once,
// on the first keyword query. Stack and facet operations never need bodies.
let index;
let searchText;
let searchRequest;
let searchRevision = 0;

function setupFilters() {
  const params = {};
  for (const key of ["backend", "scale", "modality", "axis", "symptom"]) {
    const value = $("#f-" + key).value;
    if (value) params[key] = value;
  }
  return params;
}

async function fetchTechniques() {
  const revision = ++searchRevision;
  const q = $("#q-input").value.trim();
  if (q && !searchText) {
    try {
      searchRequest ??= fetch("/static/v1/search-text.json").then(res => {
        if (!res.ok) throw new Error("Search unavailable");
        return res.json();
      });
      searchText = await searchRequest;
    } catch {
      searchRequest = null;
      if (revision === searchRevision) $("#results-count").textContent = "Could not load search text. Try again.";
      return;
    }
  }
  if (revision !== searchRevision) return;
  const { items } = index.searchTechniques({
    ...setupFilters(), q, limit: 1000,
    tier: $("#f-tier").value,
    category: $("#f-category").value,
    sort: $("#f-sort").value,
  });
  state.techniques = items;
  $("#results-count").textContent = `${items.length} technique${items.length === 1 ? "" : "s"} matched`;
  renderTable(items);

  const t12 = items.filter((t) => t.evidence_tier.startsWith("T1") || t.evidence_tier.startsWith("T2")).length;
  const t34 = items.filter((t) => t.evidence_tier.startsWith("T3") || t.evidence_tier.startsWith("T4")).length;
  const t5 = items.filter((t) => t.evidence_tier.startsWith("T5")).length;
  renderMeter("meter-t12", "meter-t12-val", t12, items.length);
  renderMeter("meter-t34", "meter-t34-val", t34, items.length);
  renderMeter("meter-t5", "meter-t5-val", t5, items.length);
}

function renderTable(items) {
  const tbody = $("#tech-tbody");
  tbody.textContent = "";
  if (items.length === 0) {
    tbody.append(
      el("tr", {}, el("td", { colspan: 7, class: "muted mono", text: "No techniques match the active filters." })),
    );
    return;
  }

  for (const t of items) {
    const edgeCount =
      (t.edges?.requires?.length ?? 0) +
      (t.edges?.synergizes_with?.length ?? 0) +
      (t.edges?.conflicts_with?.length ?? 0) +
      (t.edges?.evolved_from?.length ?? 0);
    const inStack = state.stackIds.has(t.id);

    const tr = el("tr", {}, [
      el("td", {}, [
        el("button", {
          type: "button",
          class: "row-title",
          text: t.name,
          onclick: () => openTechnique(t.id),
        }),
        el("span", { class: "row-summary", text: t.summary }),
      ]),
      el("td", { class: "mono muted", "data-label": "Era", text: String(t.era) }),
      el("td", { class: "mono muted", "data-label": "Category", text: t.category }),
      el("td", { "data-label": "Verdict" }, el("span", { class: verdictBadgeClass(t.scaling_verdict), text: t.scaling_verdict })),
      el("td", { "data-label": "Tier" }, el("span", { class: tierBadgeClass(t.evidence_tier), text: t.evidence_tier.split("_")[0] })),
      el("td", { class: "mono muted", "data-label": "Graph", text: `${edgeCount}e · ${t.observation_count}obs` }),
      el("td", { "data-label": "Action" }, [
        el("button", {
          type: "button",
          class: inStack ? "mini-btn active" : "mini-btn",
          text: inStack ? "✓ stack" : "+ stack",
          onclick: () => {
            if (state.stackIds.has(t.id)) state.stackIds.delete(t.id);
            else state.stackIds.add(t.id);
            renderStackTray();
            renderTable(state.techniques);
          },
        }),
      ]),
    ]);
    tbody.append(tr);
  }
}

async function openTechnique(id) {
  let item = state.techDetails.get(id);
  if (!item) {
    const enc = encodeURIComponent(id);
    item = await fetch(`/api/v1/techniques/${enc}`).then(res => res.ok ? res.json() : null);
    if (!item) return;
    state.techDetails.set(id, item);
  }
  state.selectedId = id;
  switchView("techniques");

  const panel = $("#detail-view");
  panel.textContent = "";
  panel.hidden = false;

  const head = el("div", { class: "detail-head" }, [
    el("div", {}, [
      el("div", { class: "kicker", text: `${item.category} · era ${item.era} · ${item.rel_path}` }),
      el("h2", { text: item.name }),
      el("p", { class: "muted", text: item.summary }),
      el("div", { class: "detail-tags" }, [
        el("span", { class: tierBadgeClass(item.evidence_tier), text: item.evidence_tier }),
        el("span", { class: verdictBadgeClass(item.scaling_verdict), text: item.scaling_verdict }),
        ...(item.blast_radius ? [el("span", { class: "badge", text: `blast:${item.blast_radius}` })] : []),
        ...item.hardware_backends.map(text => el("span", { class: "badge badge-warm", text })),
        ...item.modalities.map((m) => el("span", { class: "badge", text: m })),
        ...item.optimizes.map((a) => el("span", { class: "badge badge-blue", text: `+${a}` })),
        ...item.trades_off.map((a) => el("span", { class: "badge badge-rust", text: `-${a}` })),
      ]),
    ]),
    el("button", {
      type: "button",
      class: "mini-btn",
      text: "Close ×",
      onclick: () => {
        panel.hidden = true;
      },
    }),
  ]);

  panel.append(head);

  // Lite-Graph 1-Hop Neighborhood Strip
  const allEdges = [
    ...item.neighborhood.outgoing.map((e) => ({ dir: "→", ...e })),
    ...item.neighborhood.incoming.map((e) => ({ dir: "←", ...e })),
  ];
  const graphStrip = el("div", { class: "graph-strip" }, [
    el("div", { class: "kicker", text: `Lite-Graph 1-Hop Neighborhood (${allEdges.length} edges)` }),
    allEdges.length === 0
      ? el("span", { class: "muted-note", text: "No recorded graph edges yet." })
      : el(
          "div",
          { class: "edge-list" },
          allEdges.map((e) =>
            el(
              "button",
              {
                type: "button",
                class: "edge-chip",
                onclick: () => openTechnique(e.id),
              },
              [
                el("span", { class: edgeTone(e.rel), text: `${e.dir} ${e.rel}` }),
                el("span", { text: e.id }),
              ],
            ),
          ),
        ),
  ]);
  panel.append(graphStrip);

  // Empirical Observations
  if (item.observations?.length) {
    const obsSection = el("div", {}, [
      el("div", { class: "kicker", text: `Empirical Observations (${item.observations.length})` }),
      el(
        "div",
        { class: "obs-list" },
        item.observations.map((o) =>
          el("div", { class: "obs-card" }, [
            el("div", { class: "obs-head" }, [
              el("strong", { text: o.source_label }),
              el("span", {
                class: o.outcome === "positive" ? "badge badge-blue" : o.outcome === "negative" ? "badge badge-rust" : "badge badge-warm",
                text: `${o.outcome} · ${o.metric}`,
              }),
            ]),
            el("div", { class: "obs-delta", "data-outcome": o.outcome, text: o.delta }),
            o.scale
              ? el("div", {
                  class: "mono muted",
                  text: Object.entries(o.scale)
                    .map(([k, v]) => `${k}=${v}`)
                    .join(" · "),
                })
              : null,
            o.notes ? el("p", { style: "margin:6px 0 4px", text: o.notes }) : null,
            el("div", { class: "mono muted" }, [
              el("a", { href: o.source_url, target: "_blank", rel: "noreferrer", class: "blue", text: `${o.locator} ↗` }),
            ]),
          ]),
        ),
      ),
    ]);
    panel.append(obsSection);
  }

  // Markdown Prose
  const prose = el("div", { class: "prose-body" });
  prose.append(renderMarkdownSafe(item.body));
  panel.append(prose);
  panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

// --- Stack Check ---
function runStackCheck(rawIds) {
  const ids = rawIds.split(/[,\s]+/).filter(Boolean);
  if (!ids.length) {
    $("#stack-result").textContent = "Enter at least one technique ID.";
    return;
  }
  renderStackCheck(index.checkStack(ids, $("#stack-backend").value));
}

function recommendStack() {
  const limit = $("#recommend-limit");
  if (!limit.reportValidity()) return;
  const result = index.recommendForSetup({
    ...setupFilters(),
    backend: $("#stack-backend").value || undefined,
    limit: limit.valueAsNumber,
  });
  if (!result.recommendations.length) {
    $("#stack-result").textContent = "No techniques match this setup.";
    return;
  }
  $("#stack-ids-input").value = result.stack_check.checked_ids.join(", ");
  renderStackCheck(result.stack_check, result);
}

function renderStackCheck(data, result) {
  const out = $("#stack-result");
  out.textContent = "";

  const makeCard = (title, tone, items, emptyText) =>
    el("div", { class: "info-card" }, [
      el("div", { class: `kicker ${tone}`, text: `${title} (${items.length})` }),
      items.length === 0
        ? el("span", { class: "muted-note", text: emptyText })
        : el("ul", {}, items.map((txt) => el("li", { class: "mono", text: txt }))),
    ]);

  if (result) {
    const picks = el("div", { class: "info-card" }, [
      el("div", { class: "kicker blue", text: "Recommended techniques" }),
      el("div", { class: "detail-tags" }, result.recommendations.map(t =>
        el("button", { type: "button", class: "badge badge-blue", text: t.name, onclick: () => openTechnique(t.id) }))),
    ]);
    out.append(picks, makeCard("Skipped conflicts", "warm",
      result.skipped_conflicts.map(t => t.id + " conflicts with " + t.conflicts_with.join(", ")), "None skipped."));
  }
  if ($("#stack-backend").value) {
    out.append(makeCard("Backend warnings", "rust", data.backend_warnings.map(w => w.reason), "No backend incompatibilities detected."));
  }
  out.append(
    makeCard("Conflicts", "rust", data.conflicts.map((c) => c.direction), "No direct conflicts detected."),
    makeCard(
      "Missing Prerequisites",
      "warm",
      data.missing_prerequisites.map((p) => `${p.technique} requires ${p.requires} (${p.requires_name})`),
      "All listed prerequisites are satisfied.",
    ),
    makeCard("Active Synergies", "blue", data.active_synergies.map((s) => `${s.a} ↔ ${s.b}`), "No explicit synergy pairs recorded."),
    makeCard(
      "Scale & Epistemic Warnings",
      "warm",
      data.scale_warnings.map((w) => `${w.id} [${w.verdict} · ${w.evidence_tier}]`),
      "No scale or evidence warnings recorded.",
    ),
  );
  if (data.unknown_ids.length) {
    out.append(makeCard("Unknown IDs", "rust", data.unknown_ids, ""));
  }
}

// --- Recipes, Playbooks, Open Problems, Sources ---
function renderSources() {
  const query = ($("#sources-filter")?.value || "").trim().toLowerCase();
  const host = state.activeSourceHost;

  const filtered = state.sources.filter((s) => {
    if (host && s.host !== host) return false;
    if (!query) return true;
    return (
      s.title.toLowerCase().includes(query) ||
      s.url.toLowerCase().includes(query) ||
      s.host.toLowerCase().includes(query) ||
      (s.technique_ids || []).some((id) => id.toLowerCase().includes(query)) ||
      (s.recipe_ids || []).some((id) => id.toLowerCase().includes(query)) ||
      (s.lab_ids || []).some((id) => id.toLowerCase().includes(query))
    );
  });

  $("#sources-count").textContent = `${filtered.length} of ${state.sources.length} canonical primary source${state.sources.length === 1 ? "" : "s"}`;

  const list = $("#sources-list");
  list.textContent = "";
  if (filtered.length === 0) {
    list.append(el("div", { class: "info-card muted mono", text: "No sources match the active filter." }));
    return;
  }

  for (const s of filtered) {
    const chips = [];
    for (const tid of s.technique_ids || []) {
      chips.push(el("button", { type: "button", class: "badge badge-blue", text: tid, onclick: () => openTechnique(tid) }));
    }
    for (const rid of s.recipe_ids || []) {
      chips.push(el("span", { class: "badge badge-warm", text: `recipe:${rid}` }));
    }
    for (const lid of s.lab_ids || []) {
      chips.push(
        el("button", {
          type: "button",
          class: "badge",
          text: `lab:${lid}`,
          onclick: () => {
            switchView("labs");
            history.replaceState(null, "", "#labs");
            const inp = $("#labs-filter");
            if (inp) {
              inp.value = lid;
              renderLabs();
            }
          },
        }),
      );
    }

    list.append(
      el("article", { class: "info-card" }, [
        el("div", { class: "line" }, [
          el("a", {
            class: "source-link",
            href: s.url,
            target: "_blank",
            rel: "noopener noreferrer",
            text: `${s.title} ↗`,
          }),
          el("div", { class: "detail-tags", style: "margin-top:0" }, [
            el("span", { class: "badge badge-nowrap", text: s.host }),
            el("span", { class: "badge badge-warm badge-nowrap", text: s.kind }),
          ]),
        ]),
        el("span", { class: "source-url", text: s.url }),
        chips.length ? el("div", { class: "detail-tags", style: "margin-top:0" }, chips) : null,
      ]),
    );
  }
}

function renderSourceHostChips() {
  const tray = $("#sources-hosts");
  if (!tray) return;
  tray.textContent = "";
  const counts = new Map();
  for (const s of state.sources) counts.set(s.host, (counts.get(s.host) || 0) + 1);
  const sorted = [...counts.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));

  const makeChip = (hostVal, label) =>
    el("button", {
      type: "button",
      class: "host-chip",
      "aria-pressed": String(state.activeSourceHost === hostVal),
      text: label,
      onclick: () => {
        state.activeSourceHost = hostVal;
        renderSourceHostChips();
        renderSources();
      },
    });

  tray.append(makeChip("", `All (${state.sources.length})`));
  for (const [host, count] of sorted) {
    tray.append(makeChip(host, `${host} (${count})`));
  }
}

const LAB_HW_FILTERS = [
  { key: "", label: "All Fleets" },
  { key: "h100", label: "NVIDIA H100/H200" },
  { key: "h800", label: "NVIDIA H800" },
  { key: "gb200", label: "Blackwell GB200" },
  { key: "gh200", label: "Grace Hopper GH200" },
  { key: "tpu", label: "Google TPU" },
  { key: "trainium", label: "AWS Trainium" },
  { key: "mi250x", label: "AMD MI250X" },
  { key: "roce", label: "RoCEv2 / Ethernet" },
  { key: "infiniband", label: "InfiniBand" },
];

function renderLabHwChips() {
  const tray = $("#labs-hw-chips");
  if (!tray) return;
  tray.textContent = "";
  for (const f of LAB_HW_FILTERS) {
    tray.append(
      el("button", {
        type: "button",
        class: "host-chip",
        "aria-pressed": String(state.activeLabHw === f.key),
        text: f.label,
        onclick: () => {
          state.activeLabHw = f.key;
          renderLabHwChips();
          renderLabs();
        },
      }),
    );
  }
}

function renderLabs() {
  const query = ($("#labs-filter")?.value || "").trim().toLowerCase();
  const hwKey = state.activeLabHw;
  const filtered = state.labs.filter((l) => {
    const hwHay = [
      ...l.primary_accelerators,
      ...(l.interconnects || []),
      ...l.hardware_fleet.flatMap((h) => [h.cluster_or_fleet, h.accelerators, h.scale, h.interconnect, ...(h.frameworks || [])]),
    ]
      .join(" ")
      .toLowerCase();
    if (hwKey) {
      if (hwKey === "h100") {
        if (!hwHay.includes("h100") && !hwHay.includes("h200")) return false;
      } else if (!hwHay.includes(hwKey)) {
        return false;
      }
    }
    if (!query) return true;
    const hay = [
      l.id,
      l.name,
      l.region,
      l.openness,
      l.summary,
      hwHay,
      ...l.flagship_models,
      ...l.signature_techniques,
      ...(l.recipes || []),
    ]
      .join(" ")
      .toLowerCase();
    return hay.includes(query);
  });

  const countEl = $("#labs-count");
  if (countEl) countEl.textContent = `${filtered.length} of ${state.labs.length} frontier lab dossier${state.labs.length === 1 ? "" : "s"}`;

  const list = $("#labs-list");
  if (!list) return;
  list.textContent = "";
  if (filtered.length === 0) {
    list.append(el("div", { class: "info-card muted mono", text: "No frontier lab dossiers match the active filter." }));
    return;
  }

  for (const l of filtered) {
    const fleetRows = l.hardware_fleet.map((h) =>
      el("tr", {}, [
        el("td", { text: h.cluster_or_fleet }),
        el("td", { text: h.accelerators }),
        el("td", { class: "mono", text: h.scale }),
        el("td", { text: h.interconnect }),
        el("td", { text: (h.models || []).join(", ") }),
        el("td", {}, el("span", { class: tierBadgeClass(h.evidence_tier), text: h.evidence_tier.split("_")[0] })),
      ]),
    );

    const fleetTable = el(
      "div",
      { class: "prose-table-wrap", style: "margin:10px 0" },
      el("table", { class: "prose-table" }, [
        el(
          "thead",
          {},
          el("tr", {}, [
            el("th", { text: "Cluster / Fleet" }),
            el("th", { text: "Accelerators" }),
            el("th", { text: "Scale" }),
            el("th", { text: "Interconnect" }),
            el("th", { text: "Models" }),
            el("th", { text: "Tier" }),
          ]),
        ),
        el("tbody", {}, fleetRows),
      ]),
    );

    const dossierBox = el("div", { class: "prose-body", hidden: "", style: "margin-top:12px" });
    const toggleBtn = el("button", {
      type: "button",
      class: "mini-btn",
      text: "Read full dossier ▾",
      onclick: async () => {
        if (!dossierBox.hidden) {
          dossierBox.hidden = true;
          toggleBtn.textContent = "Read full dossier ▾";
          return;
        }
        toggleBtn.textContent = "Loading…";
        let full = state.labBodies.get(l.id);
        if (!full) {
          const enc = encodeURIComponent(l.id);
          full = await fetch(`/api/v1/labs/${enc}`).then(res => res.ok ? res.json() : null);
          if (!full) return;
          state.labBodies.set(l.id, full);
        }
        dossierBox.textContent = "";
        dossierBox.append(renderMarkdownSafe(full.body || ""));
        if (full.documents?.length) {
          dossierBox.append(
            el("div", { class: "kicker", style: "margin-top:18px", text: `Lab Sub-Dossiers (${full.documents.length})` }),
          );
          for (const doc of full.documents) {
            const subProse = el("div", { class: "prose-body" });
            subProse.append(renderMarkdownSafe(doc.body || ""));
            dossierBox.append(
              el("div", { class: "obs-card", style: "margin-top:10px" }, [
                el("div", { class: "obs-head" }, [
                  el("strong", { text: doc.title }),
                  el("span", {
                    class: "badge badge-blue",
                    text: `${doc.kind}${doc.year ? ` · ${doc.year}` : ""} · ${doc.rel_path}`,
                  }),
                ]),
                el("p", { class: "muted", style: "margin:6px 0", text: doc.summary }),
                doc.techniques?.length
                  ? el(
                      "div",
                      { class: "detail-tags", style: "margin-bottom:8px" },
                      doc.techniques.map((tid) =>
                        el("button", { type: "button", class: "badge badge-blue", text: tid, onclick: () => openTechnique(tid) }),
                      ),
                    )
                  : null,
                subProse,
              ]),
            );
          }
        }
        if (full.sources?.length) {
          dossierBox.append(
            el("div", { class: "kicker", style: "margin-top:14px", text: `Verified Primary Sources (${full.sources.length})` }),
            el(
              "ul",
              {},
              full.sources.map((s) =>
                el("li", {}, [
                  el("a", { href: s.url, target: "_blank", rel: "noopener noreferrer", class: "blue", text: `${s.title} ↗` }),
                  el("span", { class: "mono muted", text: ` [${s.kind}]` }),
                ]),
              ),
            ),
          );
        }
        dossierBox.hidden = false;
        toggleBtn.textContent = "Hide dossier ▴";
      },
    });

    list.append(
      el("article", { class: "info-card" }, [
        el("div", { class: "line" }, [
          el("div", {}, [
            el("div", {
              class: "kicker",
              text: `${l.region} · ${l.openness} · ${l.rel_path}${l.doc_count ? ` · +${l.doc_count} sub-doc${l.doc_count === 1 ? "" : "s"}` : ""}`,
            }),
            el("h3", { style: "margin:4px 0 0", text: l.name }),
          ]),
          toggleBtn,
        ]),
        el("p", { class: "muted", text: l.summary }),
        el("div", { class: "detail-tags" }, [
          ...l.primary_accelerators.map((a) => el("span", { class: "badge badge-warm", text: a })),
          ...(l.interconnects || []).map((ic) => el("span", { class: "badge", text: ic })),
        ]),
        fleetTable,
        el("div", { class: "kicker", style: "margin-top:8px", text: `Signature Techniques (${l.signature_techniques.length})` }),
        el("div", { class: "detail-tags" }, [
          ...l.signature_techniques.map((tid) =>
            el("button", { type: "button", class: "badge badge-blue", text: tid, onclick: () => openTechnique(tid) }),
          ),
          ...(l.recipes || []).map((rid) => el("span", { class: "badge badge-warm", text: `recipe:${rid}` })),
        ]),
        dossierBox,
      ]),
    );
  }
}

async function loadSecondaryCollections() {
  const [rData, lData, pData, opData, sData] = await Promise.all([
    fetch("/api/v1/recipes").then((r) => r.json()),
    fetchStaticOrApi("/static/v1/labs.json", "/api/v1/labs"),
    fetch("/api/v1/playbooks").then((r) => r.json()),
    fetch("/api/v1/open-problems").then((r) => r.json()),
    fetchStaticOrApi("/static/v1/sources.json", "/api/v1/sources"),
  ]);
  state.recipes = rData?.items ?? [];
  state.labs = lData?.items ?? [];
  state.playbooks = pData?.items ?? [];
  state.problems = opData?.items ?? [];
  state.sources = sData?.items ?? [];
  renderLabHwChips();
  renderLabs();
  renderSourceHostChips();
  renderSources();

  // Populate Recipe Diff selectors & list
  const selA = $("#diff-a");
  const selB = $("#diff-b");
  selA.textContent = "";
  selB.textContent = "";
  for (const r of state.recipes) {
    selA.append(el("option", { value: r.id, text: `${r.name} (${r.year})` }));
    selB.append(el("option", { value: r.id, text: `${r.name} (${r.year})` }));
  }
  if (state.recipes.length >= 2) selB.selectedIndex = 1;

  const rList = $("#recipes-list");
  rList.textContent = "";
  for (const r of state.recipes) {
    rList.append(
      el("article", { class: "info-card" }, [
        el("div", { class: "line" }, [
          el("h3", { text: r.name }),
          el("span", { class: "mono muted", text: `${r.year} · ${r.params_total} (${r.params_active ?? r.params_total} active) · ${r.tokens}` }),
        ]),
        el("p", { class: "muted", text: r.summary }),
        el(
          "div",
          { class: "detail-tags" },
          r.techniques.map((tid) =>
            el("button", { type: "button", class: "badge badge-blue", text: tid, onclick: () => openTechnique(tid) }),
          ),
        ),
      ]),
    );
  }

  const pList = $("#playbooks-list");
  pList.textContent = "";
  for (const p of state.playbooks) {
    const prose = el("div", { class: "prose-body" });
    prose.append(renderMarkdownSafe(p.body));
    pList.append(
      el("article", { class: "info-card" }, [
        el("div", { class: "kicker", text: `Target: ${p.target_scale_regimes.join(" · ")}` }),
        el("h3", { text: p.name }),
        el("p", { class: "muted", text: p.summary }),
        prose,
      ]),
    );
  }

  const opList = $("#problems-list");
  opList.textContent = "";
  for (const op of state.problems) {
    const prose = el("div", { class: "prose-body" });
    prose.append(renderMarkdownSafe(op.body));
    opList.append(
      el("article", { class: "info-card" }, [
        el("div", { class: "kicker warm", text: `${op.status} · ${op.modalities.join(", ")}` }),
        el("h3", { text: op.name }),
        el("p", { class: "muted", text: op.summary }),
        prose,
      ]),
    );
  }
}

function diffRecipesLocal(aId, bId) {
  const a = state.recipes.find((r) => r.id === aId);
  const b = state.recipes.find((r) => r.id === bId);
  if (!a || !b) return null;

  const byId = new Map(state.allTechniques.map((t) => [t.id, t]));
  const setA = new Set(a.techniques);
  const setB = new Set(b.techniques);
  const shared = a.techniques.filter((t) => setB.has(t));
  const onlyInA = a.techniques.filter((t) => !setB.has(t));
  const onlyInB = b.techniques.filter((t) => !setA.has(t));

  const evolutions = [];
  for (const tb of onlyInB) {
    const tech = byId.get(tb);
    for (const parent of tech?.edges?.evolved_from || []) {
      if (onlyInA.includes(parent)) {
        evolutions.push({ from: parent, to: tb });
      }
    }
  }

  return {
    recipe_a: { id: a.id, name: a.name, year: a.year, params_total: a.params_total, tokens: a.tokens },
    recipe_b: { id: b.id, name: b.name, year: b.year, params_total: b.params_total, tokens: b.tokens },
    shared,
    only_in_a: onlyInA,
    only_in_b: onlyInB,
    direct_evolutions: evolutions,
  };
}

async function runRecipeDiff() {
  const a = $("#diff-a").value;
  const b = $("#diff-b").value;
  if (!a || !b) return;
  let d = state.recipes.length > 0 && state.allTechniques.length > 0 ? diffRecipesLocal(a, b) : null;
  if (!d) {
    const res = await fetch(`/api/v1/recipes/diff?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`);
    d = await res.json();
  }
  const out = $("#diff-output");
  out.textContent = "";
  const chipList = (ids, cls) =>
    el(
      "div",
      { class: "detail-tags" },
      ids.length
        ? ids.map((id) => el("button", { type: "button", class: `badge ${cls}`, text: id, onclick: () => openTechnique(id) }))
        : [el("span", { class: "muted-note", text: "None" })],
    );

  out.append(
    el("div", { class: "info-card" }, [
      el("div", { class: "kicker blue", text: `Shared Techniques (${d.shared.length})` }),
      chipList(d.shared, "badge-blue"),
    ]),
    el("div", { class: "info-card" }, [
      el("div", { class: "kicker warm", text: `Only in ${d.recipe_a.name} (${d.only_in_a.length})` }),
      chipList(d.only_in_a, "badge-warm"),
    ]),
    el("div", { class: "info-card" }, [
      el("div", { class: "kicker blue", text: `Only in ${d.recipe_b.name} (${d.only_in_b.length})` }),
      chipList(d.only_in_b, "badge-blue"),
    ]),
  );
  if (d.direct_evolutions?.length) {
    out.append(
      el("div", { class: "info-card" }, [
        el("div", { class: "kicker blue", text: `Direct Evolutionary Leaps (${d.direct_evolutions.length})` }),
        el("ul", {}, d.direct_evolutions.map((e) => el("li", { class: "mono", text: `${e.from}  →  ${e.to}` }))),
      ]),
    );
  }
}

// --- Bootstrap ---
async function init() {
  initTheme();
  initDock();
  initTabs();

  const manifestRes = await fetch("/api/v1/manifest.json");
  const manifest = await manifestRes.json();
  state.manifest = manifest;

  $("#m-rev").textContent = manifest.version;
  $("#m-tech").textContent = String(manifest.counts.techniques);
  $("#m-edges").textContent = String(manifest.counts.edges);
  $("#m-recipes").textContent = String(manifest.counts.recipes);
  if ($("#m-labs")) $("#m-labs").textContent = String(manifest.counts.labs ?? 0);
  if ($("#m-sources")) $("#m-sources").textContent = String(manifest.counts.sources);

  const fillSelect = (sel, items, labelFn) => {
    const node = $(sel);
    for (const item of items) {
      node.append(el("option", { value: item.id, text: labelFn(item) }));
    }
  };

  for (const sel of ["#f-backend", "#stack-backend"]) {
    fillSelect(sel, manifest.taxonomy.hardware_backends, x => x.name);
  }
  fillSelect("#f-modality", manifest.taxonomy.modalities, (x) => x.name);
  fillSelect("#f-scale", manifest.taxonomy.scale_regimes, (x) => `${x.label} (${x.id})`);
  fillSelect("#f-axis", manifest.taxonomy.optimization_axes, (x) => x.name);
  fillSelect("#f-tier", manifest.taxonomy.evidence_tiers, (x) => `${x.short} · ${x.name}`);
  fillSelect("#f-symptom", manifest.taxonomy.symptoms, (x) => x.label);
  fillSelect(
    "#f-category",
    manifest.taxonomy.categories,
    (x) => `${x.name} (${manifest.category_counts[x.id] ?? 0})`,
  );

  const data = await fetchStaticOrApi("/static/v1/techniques.json", "/api/v1/techniques?limit=1000");
  state.allTechniques = data.items;
  index = new TechniqueIndex(state.allTechniques, id => searchText[id]);

  $("#recommend-submit").addEventListener("click", recommendStack);
  $("#stack-backend").addEventListener("change", () => {
    $("#stack-result").textContent = "";
    if ($("#stack-ids-input").value.trim()) runStackCheck($("#stack-ids-input").value);
  });
  $("#f-backend").addEventListener("change", () => {
    $("#stack-backend").value = $("#f-backend").value;
    $("#stack-result").textContent = "";
  });

  let timer;
  $("#q-input").addEventListener("input", () => {
    clearTimeout(timer);
    timer = setTimeout(fetchTechniques, 120);
  });

  for (const sel of ["#f-backend", "#f-modality", "#f-scale", "#f-axis", "#f-tier", "#f-symptom", "#f-category", "#f-sort"]) {
    $(sel).addEventListener("change", fetchTechniques);
  }

  $("#reset-filters").addEventListener("click", () => {
    $("#q-input").value = "";
    for (const sel of ["#f-backend", "#f-modality", "#f-scale", "#f-axis", "#f-tier", "#f-symptom", "#f-category"]) {
      $(sel).value = "";
    }
    $("#f-sort").value = "relevance";
    $("#stack-backend").value = "";
    $("#stack-result").textContent = "";
    fetchTechniques();
  });

  $("#clear-stack").addEventListener("click", () => {
    state.stackIds.clear();
    renderStackTray();
    renderTable(state.techniques);
  });

  $("#run-stack-btn").addEventListener("click", () => {
    const joined = [...state.stackIds].join(", ");
    $("#stack-ids-input").value = joined;
    switchView("stack");
    runStackCheck(joined);
  });

  $("#stack-check-submit").addEventListener("click", () => {
    runStackCheck($("#stack-ids-input").value);
  });

  $("#diff-run").addEventListener("click", runRecipeDiff);
  $("#labs-filter")?.addEventListener("input", renderLabs);
  $("#sources-filter")?.addEventListener("input", renderSources);

  // Keyboard shortcut: "/" focuses search
  window.addEventListener("keydown", (e) => {
    if (e.key === "/" && document.activeElement?.tagName !== "INPUT" && document.activeElement?.tagName !== "TEXTAREA") {
      e.preventDefault();
      $("#q-input").focus();
    }
  });

function formatStarCount(n) {
  if (n >= 1000) return `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k`;
  return String(n);
}

async function loadGitHubStars() {
  const countEl = $("#gh-star-count");
  if (!countEl) return;
  const cacheKey = "gh_stars_Sudhendra_pretrain-index";
  try {
    const cached = JSON.parse(sessionStorage.getItem(cacheKey) || "null");
    if (cached && typeof cached.count === "number" && Date.now() - cached.ts < 5 * 60 * 1000) {
      countEl.textContent = formatStarCount(cached.count);
      countEl.hidden = false;
      return;
    }
  } catch {}
  try {
    const res = await fetch("https://api.github.com/repos/Sudhendra/pretrain-index", {
      headers: { Accept: "application/vnd.github+json" },
    });
    if (!res.ok) return;
    const data = await res.json();
    if (typeof data.stargazers_count === "number") {
      countEl.textContent = formatStarCount(data.stargazers_count);
      countEl.hidden = false;
      try {
        sessionStorage.setItem(cacheKey, JSON.stringify({ count: data.stargazers_count, ts: Date.now() }));
      } catch {}
    }
  } catch {}
}

  await Promise.all([fetchTechniques(), loadSecondaryCollections()]);
  loadGitHubStars();
}

init();
