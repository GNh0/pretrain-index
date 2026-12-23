// Shared by the corpus linter and section retrieval. A shorter fence, or a
// different delimiter inside a code example, cannot close the outer block.
export function markdownFence(line: string, open: string) {
  const marker = line.match(/^\s*(`{3,}|~{3,})(.*)$/);
  if (!marker) return open;
  if (!open) return marker[1];
  return marker[1].startsWith(open) && !marker[2].trim() ? "" : open;
}

function slug(text: string) {
  return text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
}

const equivalentHeadings = new Map([
  ["pseudocode", ["clean room architecture"]],
  ["gotchas", ["failure modes", "tradeoffs"]],
]);

export function sliceMarkdownSections(body: string, sections: string[]) {
  const selectors = sections.map(slug).filter(Boolean).flatMap(s => [s, ...(equivalentHeadings.get(s) ?? [])]);
  const lines = body.split(/\r?\n/);
  const headings: { title: string; key: string; start: number; hasCode: boolean }[] = [];
  let fence = "";
  for (const [start, line] of lines.entries()) {
    const previous = fence;
    fence = markdownFence(line, fence);
    if (previous) continue;
    const current = headings.at(-1);
    if (fence && current) current.hasCode = true;
    const heading = line.match(/^ {0,3}##[ \t]+(.+?)\s*$/);
    if (heading) {
      const title = heading[1].replace(/\s+#+$/, "");
      headings.push({ title, key: slug(title), start, hasCode: false });
    }
  }

  // Some guides embed the example in their mechanism instead of a dedicated section.
  const embedded = selectors.includes("pseudocode") && !headings.some(h => h.key.includes("pseudocode"));
  const selected: string[] = [];
  for (const [i, h] of headings.entries()) {
    if (selectors.some(selector => h.key.includes(selector)) || (embedded && h.hasCode && h.key.startsWith("mechanism"))) {
      selected.push(lines.slice(h.start, headings[i + 1]?.start).join("\n").trimEnd());
    }
  }
  return { body: selected.join("\n\n"), available_sections: headings.map(h => h.title) };
}
