import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import { STATIC_DIR } from "./build.ts";
import { ROOT_DIR } from "./schema.ts";
import type { StaticAssetProvider } from "./store.ts";

const WEB_DIR = resolve(ROOT_DIR, "web");

const WEB_TYPES: Record<string, string> = {
  "index.html": "text/html; charset=utf-8",
  "styles.css": "text/css; charset=utf-8",
  "search-scoring.js": "text/javascript; charset=utf-8",
  "search-text.json": "application/json",
  "app.js": "text/javascript; charset=utf-8",
  "favicon.svg": "image/svg+xml",
};

function readTextIfExists(path: string): string | null {
  return existsSync(path) ? readFileSync(path, "utf8") : null;
}

export function createNodeAssetProvider(): StaticAssetProvider {
  return {
    getAgentsMd: () => readTextIfExists(resolve(ROOT_DIR, "AGENTS.md")),
    getLlmsTxt: () => readTextIfExists(resolve(STATIC_DIR, "llms.txt")),
    getManifestJson: () => readTextIfExists(resolve(STATIC_DIR, "manifest.json")),
    getIndexJsonl: () => readTextIfExists(resolve(STATIC_DIR, "index.jsonl")),
    getGraphJson: () => readTextIfExists(resolve(STATIC_DIR, "graph.json")),
    getWebAsset(filename: string) {
      if (filename === "og.png") {
        const ogPath = resolve(ROOT_DIR, "assets/social-preview.png");
        if (!existsSync(ogPath)) return null;
        return { content: readFileSync(ogPath), contentType: "image/png" };
      }
      const contentType = WEB_TYPES[filename];
      if (!contentType) return null;
      const generated = filename === "search-scoring.js" || filename === "search-text.json";
      const fullPath = resolve(generated ? STATIC_DIR : WEB_DIR, filename);
      if (!existsSync(fullPath)) return null;
      return { content: readFileSync(fullPath), contentType };
    },
  };
}
