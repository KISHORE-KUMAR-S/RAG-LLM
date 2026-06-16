/**
 * Production LangGraph agent with:
 *   - Retry on failure (model fallback)
 *   - Graceful error handling
 *   - LangSmith tracing (via env LANGCHAIN_* vars, same as Python)
 *
 * Mirrors the Python app/agent.py module using LangGraph.js + @langchain/ollama.
 */
import {
  StateGraph,
  Annotation,
  START,
  END,
  messagesStateReducer,
  MemorySaver,
} from "@langchain/langgraph";
import { ChatOllama } from "@langchain/ollama";
import {
  HumanMessage,
  AIMessage,
  AIMessageChunk,
  type BaseMessage,
} from "@langchain/core/messages";

import { getSettings } from "./config.js";

/** State for the production agent. */
const AgentState = Annotation.Root({
  messages: Annotation<BaseMessage[]>({
    reducer: messagesStateReducer,
    default: () => [],
  }),
  error: Annotation<string | null>({
    reducer: (_x, y) => y,
    default: () => null,
  }),
  retry_count: Annotation<number>({
    reducer: (_x, y) => y,
    default: () => 0,
  }),
  model_used: Annotation<string>({
    reducer: (_x, y) => y,
    default: () => "",
  }),
});

export interface InvokeResult {
  response: string;
  model_used: string;
  error: string | null;
}

export type StreamEvent =
  | { type: "token"; text: string }
  | { type: "final"; response: string; model_used: string; error: string | null };

export class ProductionAgent {
  private readonly primaryLlm: ChatOllama;
  private readonly fallbackLlm: ChatOllama;
  private readonly maxRetries: number;
  private readonly checkpointer = new MemorySaver();
  private readonly graph: ReturnType<ProductionAgent["buildGraph"]>;

  constructor() {
    const settings = getSettings();

    this.primaryLlm = new ChatOllama({
      model: settings.primaryModel,
      baseUrl: settings.ragOllamaUrl,
      temperature: 0,
      maxRetries: 0,
    });

    this.fallbackLlm = new ChatOllama({
      model: settings.fallbackModel,
      baseUrl: settings.ragOllamaUrl,
      temperature: 0,
      maxRetries: 0,
    });

    this.maxRetries = settings.maxRetries;
    this.graph = this.buildGraph();
  }

  private buildGraph() {
    const processMessage = async (state: typeof AgentState.State) => {
      try {
        const response = await this.primaryLlm.invoke(state.messages);
        return { messages: [response], error: null, model_used: "primary" };
      } catch (e) {
        return {
          error: String(e),
          retry_count: state.retry_count + 1,
          model_used: "",
        };
      }
    };

    const tryFallback = async (state: typeof AgentState.State) => {
      try {
        const response = await this.fallbackLlm.invoke(state.messages);
        return { messages: [response], error: null, model_used: "fallback" };
      } catch (e) {
        return {
          error: String(e),
          retry_count: state.retry_count + 1,
          model_used: "",
        };
      }
    };

    const handleError = (_state: typeof AgentState.State) => ({
      messages: [
        new AIMessage(
          "I'm sorry, I'm having trouble processing your request right now." +
            "Please try again in a moment.",
        ),
      ],
      model_used: "error_handler",
    });

    const routeAfterProcess = (state: typeof AgentState.State): string => {
      if (state.error == null) return "done";
      if (state.retry_count < this.maxRetries) return "fallback";
      return "error";
    };

    const routeAfterFallback = (state: typeof AgentState.State): string =>
      state.error == null ? "done" : "error";

    // Node is named "error_handler" (not "error"): LangGraph.js forbids a node
    // name that collides with a state channel, and "error" is a channel here.
    const graph = new StateGraph(AgentState)
      .addNode("process", processMessage)
      .addNode("fallback", tryFallback)
      .addNode("error_handler", handleError)
      .addEdge(START, "process")
      .addConditionalEdges("process", routeAfterProcess, {
        done: END,
        fallback: "fallback",
        error: "error_handler",
      })
      .addConditionalEdges("fallback", routeAfterFallback, {
        done: END,
        error: "error_handler",
      })
      .addEdge("error_handler", END);

    return graph.compile({ checkpointer: this.checkpointer });
  }

  /** Invoke the agent with a user message. */
  async invoke(message: string, threadId = "default"): Promise<InvokeResult> {
    const result = await this.graph.invoke(
      {
        messages: [new HumanMessage(message)],
        error: null,
        retry_count: 0,
        model_used: "",
      },
      { configurable: { thread_id: threadId } },
    );

    const last = result.messages[result.messages.length - 1];
    return {
      response: String(last.content),
      model_used: result.model_used || "unknown",
      error: result.error ?? null,
    };
  }

  /**
   * Token-level streaming variant of invoke().
   *
   * Yields {type: "token", text} for each LLM token, then one final
   * {type: "final", response, model_used, error} read from the finished state.
   *
   * Note: the error-handler node returns a whole AIMessage (no LLM call),
   * so its text arrives only in the final event — callers must render the
   * final response even when no tokens were streamed.
   */
  async *astream(
    message: string,
    threadId = "default",
  ): AsyncGenerator<StreamEvent> {
    const config = { configurable: { thread_id: threadId } };

    const stream = await this.graph.stream(
      {
        messages: [new HumanMessage(message)],
        error: null,
        retry_count: 0,
        model_used: "",
      },
      { ...config, streamMode: "messages" },
    );

    for await (const [chunk] of stream as AsyncIterable<[BaseMessage, unknown]>) {
      if (chunk instanceof AIMessageChunk && chunk.content) {
        yield { type: "token", text: String(chunk.content) };
      }
    }

    const state = await this.graph.getState(config);
    const values = state.values as typeof AgentState.State;
    const last = values.messages[values.messages.length - 1];
    yield {
      type: "final",
      response: String(last.content),
      model_used: values.model_used || "unknown",
      error: values.error ?? null,
    };
  }
}
