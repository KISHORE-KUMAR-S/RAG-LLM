import { describe, it, expect, beforeAll, vi } from "vitest";
import { AIMessage, type BaseMessage } from "@langchain/core/messages";

// ── Fake ChatOllama (replaces the real Ollama client) ──────────────────────
class FakeChatOllama {
  static instances: FakeChatOllama[] = [];
  model: string;
  responses: string[] = [];
  errors: Error[] = [];
  calls: BaseMessage[][] = [];

  constructor(opts: { model: string }) {
    this.model = opts.model;
    FakeChatOllama.instances.push(this);
  }

  async invoke(messages: BaseMessage[]): Promise<AIMessage> {
    this.calls.push(messages);
    if (this.errors.length) throw this.errors.shift();
    if (this.responses.length) return new AIMessage(this.responses.shift()!);
    return new AIMessage(`${this.model} response`);
  }
}

vi.mock("@langchain/ollama", () => ({ ChatOllama: FakeChatOllama }));

// Configure model names + retry budget via env before the agent reads settings.
beforeAll(() => {
  process.env.PRIMARY_MODEL = "primary-test-model";
  process.env.FALLBACK_MODEL = "fallback-test-model";
  process.env.MAX_RETRIES = "2";
  process.env.LANGCHAIN_TRACING_V2 = "false";
});

async function newAgent() {
  FakeChatOllama.instances = [];
  const { ProductionAgent } = await import("../src/agent.js");
  return new ProductionAgent();
}

describe("ProductionAgent", () => {
  it("uses the configured primary and fallback models", async () => {
    const agent = await newAgent();
    const [primary, fallback] = FakeChatOllama.instances;
    expect(primary.model).toBe("primary-test-model");
    expect(fallback.model).toBe("fallback-test-model");
    expect(agent).toBeDefined();
  });

  it("returns the primary response when primary succeeds", async () => {
    const agent = await newAgent();
    const [primary, fallback] = FakeChatOllama.instances;
    primary.responses.push("primary answer");

    const result = await agent.invoke("hello", "thread-a");
    expect(result).toEqual({
      response: "primary answer",
      model_used: "primary",
      error: null,
    });
    expect(primary.calls.length).toBe(1);
    expect(fallback.calls.length).toBe(0);
  });

  it("uses fallback when primary fails", async () => {
    const agent = await newAgent();
    const [primary, fallback] = FakeChatOllama.instances;
    primary.errors.push(new Error("primary down"));
    fallback.responses.push("fallback answer");

    const result = await agent.invoke("hello", "thread-b");
    expect(result.response).toBe("fallback answer");
    expect(result.model_used).toBe("fallback");
    expect(result.error).toBeNull();
    expect(primary.calls.length).toBe(1);
    expect(fallback.calls.length).toBe(1);
  });

  it("returns a graceful error when all models fail", async () => {
    const agent = await newAgent();
    const [primary, fallback] = FakeChatOllama.instances;
    primary.errors.push(new Error("primary down"));
    fallback.errors.push(new Error("fallback down"));

    const result = await agent.invoke("hello", "thread-c");
    expect(result.response).toContain("having trouble processing");
    expect(result.model_used).toBe("error_handler");
    expect(result.error).toContain("fallback down");
  });
});
