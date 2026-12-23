import bundle from "../.generated/worker-bundle.json" with { type: "json" };
import { createApp } from "./api.ts";
import { createBundleAssetProvider, MemoryCatalogStore, type WorkerBundle } from "./memory-store.ts";

const typedBundle = bundle as unknown as WorkerBundle;
const store = new MemoryCatalogStore(typedBundle);
const assets = createBundleAssetProvider(typedBundle);
const app = createApp(store, assets);

interface AnalyticsEngineDatasetLike {
  writeDataPoint(event?: { indexes?: string[]; blobs?: string[]; doubles?: number[] }): void;
}

interface WorkerEnv {
  ASSETS?: { fetch(request: Request): Promise<Response> };
  ANALYTICS_ENGINE?: AnalyticsEngineDatasetLike;
}

export default {
  async fetch(request: Request, env?: WorkerEnv): Promise<Response> {
    const start = Date.now();
    const url = new URL(request.url);
    if (url.pathname === "/og.png" && env?.ASSETS) {
      return env.ASSETS.fetch(request);
    }

    // Peek MCP JSON-RPC method/tool name on a cloned request (never consumes body for app.fetch)
    let mcpAction = "";
    if (url.pathname === "/mcp" && request.method === "POST" && env?.ANALYTICS_ENGINE) {
      try {
        const payload = (await request.clone().json()) as {
          method?: string;
          params?: { name?: string };
        };
        if (payload?.method === "tools/call" && payload?.params?.name) {
          mcpAction = `tool:${payload.params.name}`;
        } else if (typeof payload?.method === "string") {
          mcpAction = payload.method;
        }
      } catch {
        mcpAction = "parse_error";
      }
    }

    const response = await app.fetch(request);

    if (env?.ANALYTICS_ENGINE) {
      try {
        const cf = (request as Request & { cf?: { country?: string; asn?: number } }).cf;
        const ua = (request.headers.get("user-agent") ?? "").slice(0, 120);
        const query = (url.searchParams.get("q") ?? url.searchParams.get("ids") ?? "").slice(0, 80);
        env.ANALYTICS_ENGINE.writeDataPoint({
          indexes: [url.pathname.slice(0, 96)],
          blobs: [
            url.pathname.slice(0, 128),
            request.method,
            mcpAction.slice(0, 64),
            cf?.country ?? "",
            ua,
            query,
          ],
          doubles: [response.status, Date.now() - start, cf?.asn ?? 0],
        });
      } catch {
        // Telemetry must never break a request
      }
    }

    return response;
  },
};
