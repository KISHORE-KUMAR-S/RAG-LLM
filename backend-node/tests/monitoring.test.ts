import { describe, it, expect } from "vitest";
import { getLogger, MetricsCollector, RequestTimer } from "../src/monitoring.js";

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

describe("getLogger", () => {
  it("reuses a single logger instance per name", () => {
    const a = getLogger("test-logger");
    const b = getLogger("test-logger");
    expect(a).toBe(b);
  });

  it("emits structured JSON to the console", () => {
    const lines: string[] = [];
    const orig = console.log;
    console.log = (msg?: unknown) => lines.push(String(msg));
    try {
      getLogger("json-test").info("request complete", {
        thread_id: "demo-1",
        cache_hit: true,
      });
    } finally {
      console.log = orig;
    }
    const payload = JSON.parse(lines[0]);
    expect(payload.level).toBe("INFO");
    expect(payload.message).toBe("request complete");
    expect(payload.thread_id).toBe("demo-1");
    expect(payload.cache_hit).toBe(true);
    expect(payload.timestamp).toBeDefined();
  });
});

describe("MetricsCollector", () => {
  it("records a summary across requests", () => {
    const m = new MetricsCollector();
    m.recordRequest({ latencyMs: 100, inputTokens: 10, outputTokens: 5, cacheHit: true });
    m.recordRequest({ latencyMs: 200, inputTokens: 20, outputTokens: 10, error: true });
    m.recordRateLimit();
    m.recordProviderFailure();

    const s = m.summary;
    expect(s.requests_total).toBe(2);
    expect(s.errors_total).toBe(1);
    expect(s.success_rate).toBe(50);
    expect(s.avg_latency_ms).toBe(150);
    expect(s.input_tokens).toBe(30);
    expect(s.output_tokens).toBe(15);
    expect(s.cache_hits).toBe(1);
    expect(s.cache_misses).toBe(1);
    expect(s.cache_hit_rate).toBe(50);
    expect(s.rate_limit_events).toBe(1);
    expect(s.provider_failures).toBe(1);
  });

  it("increments known counters", () => {
    const m = new MetricsCollector();
    m.increment("rate_limit_exceeded");
    m.increment("provider_failure");
    expect(m.summary.rate_limit_events).toBe(1);
    expect(m.summary.provider_failures).toBe(1);
  });

  it("rejects unknown counters", () => {
    const m = new MetricsCollector();
    expect(() => m.increment("does_not_exist")).toThrow(/Unknown metric/);
  });

  it("records RAG telemetry", () => {
    const m = new MetricsCollector();
    m.recordRagRetrieval(3);
    m.recordRagRetrieval(1);
    m.recordRagFallback();
    const s = m.summary;
    expect(s.rag_retrievals).toBe(2);
    expect(s.rag_avg_chunks_used).toBe(2);
    expect(s.rag_fallbacks).toBe(1);
  });
});

describe("RequestTimer", () => {
  it("measures elapsed milliseconds", async () => {
    const timer = new RequestTimer().begin();
    await sleep(10);
    timer.end();
    expect(timer.elapsedMs).toBeGreaterThanOrEqual(1);
  });
});
