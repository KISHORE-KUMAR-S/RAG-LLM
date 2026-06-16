import { describe, it, expect, beforeEach } from "vitest";
import request from "supertest";
import { app, setComponents } from "../src/index.js";
import { ResponseCache } from "../src/cache.js";
import { MetricsCollector } from "../src/monitoring.js";
import { SecurityPipeline } from "../src/security/index.js";
import type { ProductionAgent } from "../src/agent.js";

class FakeAgent {
  response: string;
  error: Error | null;
  calls: { message: string; thread_id: string }[] = [];

  constructor(response = "agent answer", error: Error | null = null) {
    this.response = response;
    this.error = error;
  }

  async invoke(message: string, threadId = "default") {
    this.calls.push({ message, thread_id: threadId });
    if (this.error) throw this.error;
    return { response: this.response, model_used: "fake-model", error: null };
  }
}

function install(opts: {
  agent?: FakeAgent | null;
  cache?: ResponseCache | null;
  security?: SecurityPipeline | null;
  metrics?: MetricsCollector | null;
  ragRetriever?: unknown;
}) {
  setComponents({
    security: "security" in opts ? opts.security : new SecurityPipeline(),
    cache: "cache" in opts ? opts.cache : new ResponseCache(300),
    metrics: "metrics" in opts ? opts.metrics : new MetricsCollector(),
    agent: ("agent" in opts ? opts.agent : new FakeAgent()) as unknown as ProductionAgent,
    ragRetriever: (opts.ragRetriever ?? null) as never,
  });
}

beforeEach(() => {
  install({});
});

describe("operational endpoints", () => {
  it("/ root lists endpoints", async () => {
    const res = await request(app).get("/");
    expect(res.status).toBe(200);
    expect(res.body.name).toBe("Production LangGraph API");
    expect(res.body.endpoints.chat).toBe("/chat");
    expect(res.body.endpoints.metrics).toBe("/metrics");
  });

  it("/health is healthy with all components (incl. rag_retriever)", async () => {
    install({ ragRetriever: {} });
    const res = await request(app).get("/health");
    expect(res.status).toBe(200);
    expect(res.body.status).toBe("healthy");
    expect(Object.keys(res.body.checks).sort()).toEqual([
      "agent",
      "cache",
      "metrics",
      "rag_retriever",
      "security",
    ]);
  });

  it("/health reports starting when components missing", async () => {
    install({ security: null, cache: null, metrics: null, agent: null });
    const res = await request(app).get("/health");
    expect(res.status).toBe(200);
    expect(res.body.status).toBe("starting");
  });

  it("/ready returns 503 before components are ready", async () => {
    install({ security: null, cache: null, metrics: null, agent: null });
    const res = await request(app).get("/ready");
    expect(res.status).toBe(503);
    expect(res.body.error).toBe("http_error");
  });

  it("/ready returns 200 when healthy", async () => {
    install({ ragRetriever: {} });
    const res = await request(app).get("/ready");
    expect(res.status).toBe(200);
  });

  it("/metrics returns the collector summary", async () => {
    const metrics = new MetricsCollector();
    metrics.recordRequest({ latencyMs: 100, inputTokens: 10, outputTokens: 20 });
    metrics.recordRequest({ latencyMs: 200, inputTokens: 15, outputTokens: 25 });
    metrics.recordRequest({ latencyMs: 50, inputTokens: 5, outputTokens: 10, error: true });
    install({ metrics });
    const res = await request(app).get("/metrics");
    expect(res.status).toBe(200);
    expect(res.body.total_requests).toBe(3);
    expect(res.body.total_errors).toBe(1);
    expect(parseFloat(res.body.error_rate)).toBeCloseTo(33.33, 1);
    expect(res.body.avg_latency_ms).toBeCloseTo(116.67, 1);
    expect(res.body.total_input_tokens).toBe(30);
    expect(res.body.total_output_tokens).toBe(55);
  });

  it("/metrics zero-division safe", async () => {
    install({ metrics: new MetricsCollector() });
    const res = await request(app).get("/metrics");
    expect(res.body.total_requests).toBe(0);
    expect(res.body.error_rate).toBe("0.00%");
    expect(res.body.cache_hit_rate).toBe("0.00%");
  });

  it("/metrics returns 503 if uninitialised", async () => {
    install({ metrics: null });
    const res = await request(app).get("/metrics");
    expect(res.status).toBe(503);
  });

  it("/cache/stats returns cache stats", async () => {
    const cache = new ResponseCache(300);
    cache.set("hello", "cached answer", "demo");
    cache.get("hello", "demo");
    install({ cache });
    const res = await request(app).get("/cache/stats");
    expect(res.status).toBe(200);
    expect(res.body.hits).toBe(1);
    expect(res.body.cached_entries).toBe(1);
  });
});
