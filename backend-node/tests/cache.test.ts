import { describe, it, expect } from "vitest";
import { ResponseCache } from "../src/cache.js";

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

describe("ResponseCache", () => {
  it("returns null on miss and tracks stats", () => {
    const cache = new ResponseCache(60);
    expect(cache.get("What is Python?", "demo")).toBeNull();
    expect(cache.stats).toEqual({
      hits: 0,
      misses: 1,
      hit_rate: "0.0%",
      cached_entries: 0,
    });
  });

  it("normalizes query and thread_id", () => {
    const cache = new ResponseCache(60);
    cache.set("  What is Python?  ", "answer", "Demo");
    expect(cache.get("what is python?", "demo")).toBe("answer");
    expect(cache.stats.hits).toBe(1);
  });

  it("isolates same query by thread_id", () => {
    const cache = new ResponseCache(60);
    cache.set("What is LangGraph?", "thread-a-answer", "thread-a");
    cache.set("What is LangGraph?", "thread-b-answer", "thread-b");
    expect(cache.get("What is LangGraph?", "thread-a")).toBe("thread-a-answer");
    expect(cache.get("What is LangGraph?", "thread-b")).toBe("thread-b-answer");
  });

  it("expires entries after ttl", async () => {
    const cache = new ResponseCache(0.01);
    cache.set("short lived", "value", "demo");
    await sleep(20);
    expect(cache.get("short lived", "demo")).toBeNull();
    expect(cache.stats.cached_entries).toBe(0);
  });

  it("handles many interleaved reads and writes", () => {
    const cache = new ResponseCache(60);
    const results: (string | null)[] = [];
    for (let i = 0; i < 50; i++) {
      const threadId = `thread-${i % 5}`;
      cache.set(`query-${i}`, `response-${i}`, threadId);
      results.push(cache.get(`query-${i}`, threadId));
    }
    expect(results).toEqual(
      Array.from({ length: 50 }, (_, i) => `response-${i}`),
    );
    expect(cache.stats.hits).toBe(50);
    expect(cache.stats.cached_entries).toBe(50);
  });
});
