/**
 * Production LangGraph API — main Express application.
 *
 * RAG integration points (marked with // <<< RAG >>>):
 *   1. Startup: connect LanceRetriever, build ContextBuilder
 *   2. /chat:   retrieve → augment → agent.invoke → cache as normal
 *   3. /ingest: admin endpoint for document ingestion (no rate-limit applied)
 *   4. /metrics: extended with RAG counters
 *   5. /health:  extended with rag_retriever check
 *
 * Mirrors the Python app/main.py (FastAPI) module.
 */
import { timingSafeEqual } from "node:crypto";
import express, { type Request, type Response, type NextFunction } from "express";
import cors from "cors";
import helmet from "helmet";
import { rateLimit } from "express-rate-limit";

import { getSettings } from "./config.js";
import {
  ChatRequestSchema,
  IngestRequestSchema,
  type ChatResponse,
  type ErrorResponse,
  type HealthResponse,
  type MetricResponse,
  type RAGSource,
} from "./models.js";
import { SecurityPipeline } from "./security.js";
import { ResponseCache } from "./cache.js";
import { getLogger, MetricsCollector, RequestTimer } from "./monitoring.js";
import { ProductionAgent } from "./agent.js";

// <<< RAG >>>
import { LanceRetriever } from "./rag/retriever.js";
import { LateChunkingEmbedder } from "./rag/embedder.js";
import { ContextBuilder } from "./rag/contextBuilder.js";
import { DocumentIngestionPipeline } from "./rag/ingestion.js";

const VERSION = "1.0.0";
const logger = getLogger();

// ── Global singletons ───────────────────────────────────────────────────────
let security: SecurityPipeline;
let cache: ResponseCache;
let metrics: MetricsCollector;
let agent: ProductionAgent;

// <<< RAG >>> singletons
let ragRetriever: LanceRetriever | null = null;
let ragContextBuilder: ContextBuilder | null = null;

/**
 * Test seam: inject/override the global singletons. Mirrors the monkeypatch
 * pattern the Python pytest suite uses on app.main module globals.
 */
export function setComponents(c: {
  security?: SecurityPipeline | null;
  cache?: ResponseCache | null;
  metrics?: MetricsCollector | null;
  agent?: ProductionAgent | null;
  ragRetriever?: LanceRetriever | null;
  ragContextBuilder?: ContextBuilder | null;
}): void {
  if ("security" in c) security = c.security as SecurityPipeline;
  if ("cache" in c) cache = c.cache as ResponseCache;
  if ("metrics" in c) metrics = c.metrics as MetricsCollector;
  if ("agent" in c) agent = c.agent as ProductionAgent;
  if ("ragRetriever" in c) ragRetriever = c.ragRetriever ?? null;
  if ("ragContextBuilder" in c) ragContextBuilder = c.ragContextBuilder ?? null;
}

// ── Helpers ───────────────────────────────────────────────────────────────

/** Constant-time API-key comparison; empty/missing key never matches. */
function apiKeyMatches(provided: string | undefined, expected: string): boolean {
  if (!provided || !expected) return false;
  const a = Buffer.from(provided);
  const b = Buffer.from(expected);
  if (a.length !== b.length) return false;
  return timingSafeEqual(a, b);
}

class HttpError extends Error {
  constructor(
    public statusCode: number,
    public detail: string,
  ) {
    super(detail);
  }
}

/** Enforce ADMIN_API_KEY on operational endpoints when configured. */
function requireAdminKey(xApiKey: string | undefined): void {
  const expected = getSettings().adminApiKey;
  if (expected && !apiKeyMatches(xApiKey, expected)) {
    throw new HttpError(401, "Invalid or missing API key.");
  }
}

function errorBody(error: string, message?: string, detail?: string): ErrorResponse {
  return { error, message: message ?? null, detail: detail ?? null };
}

/** Estimate token count the same way the Python service does. */
function estimateTokens(text: string): number {
  return Math.floor(text.split(/\s+/).filter(Boolean).length * 1.3);
}

/** Parse "<count>/<unit>" (e.g. "20/minute") into express-rate-limit options. */
function parseRateLimit(spec: string): { windowMs: number; limit: number } {
  const [countStr, unit] = spec.split("/");
  const limit = parseInt(countStr, 10) || 20;
  const unitMs: Record<string, number> = {
    second: 1000,
    minute: 60_000,
    hour: 3_600_000,
    day: 86_400_000,
  };
  const windowMs = unitMs[(unit || "minute").trim().toLowerCase()] ?? 60_000;
  return { windowMs, limit };
}

// ── Startup ───────────────────────────────────────────────────────────────

async function startup(): Promise<void> {
  const settings = getSettings();

  logger.info("Starting production API...", {
    environment: settings.appEnv,
    primary_model: settings.primaryModel,
    rag_enabled: settings.ragEnabled,
    rag_embed_model: settings.ragEmbedModel,
    rag_db_path: settings.ragDbPath,
  });

  security = new SecurityPipeline();
  cache = new ResponseCache(settings.cacheTtlSeconds);
  metrics = new MetricsCollector();
  agent = new ProductionAgent();

  // <<< RAG >>> — connect LanceDB and build context builder
  if (settings.ragEnabled) {
    try {
      const embedder = new LateChunkingEmbedder({
        ollamaBaseUrl: settings.ragOllamaUrl,
        modelName: settings.ragEmbedModel,
      });
      ragRetriever = new LanceRetriever({
        dbPath: settings.ragDbPath,
        embedder,
        topK: settings.ragTopK,
        denseWeight: settings.ragDenseWeight,
      });
      await ragRetriever.connect();

      ragContextBuilder = new ContextBuilder(
        settings.ragMaxContextChars,
        settings.ragMinScoreThreshold,
      );
      logger.info(`RAG initialised: ${await ragRetriever.count()} chunks in store`);
    } catch (exc) {
      // RAG failure must not block API startup
      logger.error(`RAG init failed — running without RAG: ${exc}`, {
        error: String(exc),
      });
      ragRetriever = null;
      ragContextBuilder = null;
    }
  }

  logger.info("All components initialised. Ready to serve requests.");
}

// ── Express app ─────────────────────────────────────────────────────────────

const app = express();
app.use(helmet());
app.use(
  cors({
    origin: getSettings().corsOriginsList,
    methods: "*",
    allowedHeaders: "*",
  }),
);
app.use(express.json({ limit: "1mb" }));

const { windowMs, limit } = parseRateLimit(getSettings().rateLimit);
const limiter = rateLimit({
  windowMs,
  limit,
  standardHeaders: true,
  legacyHeaders: false,
  handler: (req: Request, res: Response) => {
    logger.warning("Rate limit exceeded", { path: req.path });
    if (metrics) metrics.increment("rate_limit_exceeded");
    res
      .status(429)
      .json(
        errorBody(
          "rate_limit_exceeded",
          "Too many requests. Please try again later.",
        ),
      );
  },
});

// ── Async route wrapper ──────────────────────────────────────────────────────
type AsyncHandler = (req: Request, res: Response) => Promise<void>;
const wrap =
  (fn: AsyncHandler) => (req: Request, res: Response, next: NextFunction) =>
    fn(req, res).catch(next);

// ── Endpoints ─────────────────────────────────────────────────────────────

app.get("/", (_req, res) => {
  res.json({
    name: "Production LangGraph API",
    version: VERSION,
    endpoints: {
      chat: "/chat",
      health: "/health",
      readiness: "/ready",
      metrics: "/metrics",
      cache_stats: "/cache/stats",
      ingest: "/ingest", // <<< RAG >>>
    },
  });
});

function buildHealth(): HealthResponse {
  const settings = getSettings();
  const checks: Record<string, boolean> = {
    security: security != null,
    cache: cache != null,
    metrics: metrics != null,
    agent: agent != null,
    rag_retriever: ragRetriever != null, // <<< RAG >>>
  };
  return {
    status: Object.values(checks).every(Boolean) ? "healthy" : "starting",
    environment: settings.appEnv,
    version: VERSION,
    checks,
  };
}

app.get("/health", (_req, res) => {
  res.json(buildHealth());
});

app.get("/ready", (_req, res) => {
  const health = buildHealth();
  if (health.status !== "healthy") {
    res.status(503).json(errorBody("http_error", "Service is still initialising."));
    return;
  }
  res.json(health);
});

app.get(
  "/metrics",
  wrap(async (req, res) => {
    requireAdminKey(req.header("x-api-key") ?? undefined);
    if (metrics == null) throw new HttpError(503, "Metrics collector not initialised.");
    const summary = metrics.summary;
    const total = summary.requests_total;
    const errors = summary.errors_total;
    const errorRate = total ? (errors / total) * 100 : 0;
    const body: MetricResponse = {
      total_requests: total,
      total_errors: errors,
      error_rate: `${errorRate.toFixed(2)}%`,
      avg_latency_ms: summary.avg_latency_ms,
      cache_hit_rate: `${summary.cache_hit_rate.toFixed(2)}%`,
      total_input_tokens: summary.input_tokens,
      total_output_tokens: summary.output_tokens,
      rag_retrievals: summary.rag_retrievals, // <<< RAG >>>
      rag_avg_chunks_used: summary.rag_avg_chunks_used, // <<< RAG >>>
    };
    res.json(body);
  }),
);

app.get(
  "/cache/stats",
  wrap(async (req, res) => {
    requireAdminKey(req.header("x-api-key") ?? undefined);
    if (cache == null) throw new HttpError(503, "Cache not initialised.");
    res.json(cache.stats);
  }),
);

// ── /chat — core endpoint ─────────────────────────────────────────────────

function buildRagSources(
  usedChunks: { doc_id: string; start_char: number; end_char: number; score: number; dense_rank: number | null; sparse_rank: number | null; text: string }[],
): RAGSource[] {
  return usedChunks.map((c) => ({
    doc_id: c.doc_id,
    start_char: c.start_char,
    end_char: c.end_char,
    score: Math.round(c.score * 10000) / 10000,
    dense_rank: c.dense_rank,
    sparse_rank: c.sparse_rank,
    text_preview: c.text.slice(0, 200),
  }));
}

app.post(
  "/chat",
  limiter,
  wrap(async (req, res) => {
    const body = ChatRequestSchema.parse(req.body);
    const timer = new RequestTimer().begin();
    const securityNotes: string[] = [];

    // ── Step 1: Security ──────────────────────────────────────────────────
    const [isAllowed, cleanedMessage, notes] = security.checkInput(body.message);
    securityNotes.push(...notes);

    if (!isAllowed) {
      logger.warning("Request blocked by security", {
        reason: notes,
        thread_id: body.thread_id,
      });
      metrics.recordRequest({ latencyMs: 0, error: true });
      throw new HttpError(400, "Your message was blocked by our security filters.");
    }

    // ── Step 2: Cache lookup ──────────────────────────────────────────────
    // Cache key uses the cleaned (pre-RAG) message.
    const cached = cache.get(cleanedMessage, body.thread_id);
    if (cached != null) {
      metrics.recordRequest({ latencyMs: 0, cacheHit: true });
      logger.info("Cache hit", { thread_id: body.thread_id });
      const cachedResp: ChatResponse = {
        response: cached,
        thread_id: body.thread_id,
        model_used: "cache",
        cached: true,
        processing_time_ms: 0,
        rag_sources: [],
        timestamp: new Date().toISOString(),
      };
      res.json(cachedResp);
      return;
    }

    // ── Step 3 + 4: RAG retrieval + prompt augmentation ──────────────────
    let augmentedMessage = cleanedMessage;
    let ragSources: RAGSource[] = [];

    const settings = getSettings();
    if (ragRetriever != null && settings.ragEnabled) {
      try {
        const retrieved = await ragRetriever.retrieve(
          cleanedMessage,
          null,
          body.rag_doc_filter,
        );
        const [aug, usedChunks] = ragContextBuilder!.buildPrompt(
          cleanedMessage,
          retrieved,
        );
        augmentedMessage = aug;
        ragSources = buildRagSources(usedChunks);
        metrics.recordRagRetrieval(usedChunks.length);

        logger.info("RAG augmentation complete", {
          thread_id: body.thread_id,
          chunks_retrieved: retrieved.length,
          chunks_used: usedChunks.length,
          augmented: augmentedMessage !== cleanedMessage,
        });
      } catch (exc) {
        logger.warning("RAG retrieval failed — falling back to bare query", {
          thread_id: body.thread_id,
          error: String(exc),
        });
        metrics.recordRagFallback();
        augmentedMessage = cleanedMessage;
      }
    }

    // ── Step 5: Agent invoke ──────────────────────────────────────────────
    let result;
    try {
      result = await agent.invoke(augmentedMessage, body.thread_id);
    } catch (exc) {
      logger.error(`Agent invocation failed: ${exc}`, {
        thread_id: body.thread_id,
        error: String(exc),
      });
      metrics.recordProviderFailure();
      metrics.recordRequest({ latencyMs: 0, error: true });
      throw new HttpError(500, "An error occurred while processing your request.");
    }

    const responseText = result.response;
    const modelUsed = result.model_used;

    // ── Step 6: Output validation ─────────────────────────────────────────
    const [validatedResponse, outputWarnings] = security.checkOutput(responseText);
    securityNotes.push(...outputWarnings);

    // ── Step 7: Cache store ───────────────────────────────────────────────
    if (validatedResponse !== "[Response blocked; potentially harmful content]") {
      try {
        cache.set(cleanedMessage, validatedResponse, body.thread_id);
      } catch (exc) {
        logger.warning("Cache write failed", {
          thread_id: body.thread_id,
          error: String(exc),
        });
      }
    }

    timer.end();

    // ── Step 8: Metrics + response ────────────────────────────────────────
    metrics.recordRequest({
      latencyMs: timer.elapsedMs,
      inputTokens: estimateTokens(cleanedMessage),
      outputTokens: estimateTokens(validatedResponse),
      cacheHit: false,
    });

    if (securityNotes.length) {
      logger.info("Security notes", {
        notes: securityNotes,
        thread_id: body.thread_id,
      });
    }

    logger.info("Request completed", {
      thread_id: body.thread_id,
      model_used: modelUsed,
      latency_ms: Math.round(timer.elapsedMs * 100) / 100,
      rag_sources: ragSources.length,
    });

    const response: ChatResponse = {
      response: validatedResponse,
      thread_id: body.thread_id,
      model_used: modelUsed,
      cached: false,
      processing_time_ms: Math.round(timer.elapsedMs * 100) / 100,
      rag_sources: ragSources,
      timestamp: new Date().toISOString(),
    };
    res.json(response);
  }),
);

// ── /chat/stream — SSE streaming variant of /chat ─────────────────────────

function sse(event: string, data: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`;
}

app.post(
  "/chat/stream",
  limiter,
  wrap(async (req, res) => {
    const body = ChatRequestSchema.parse(req.body);

    // Input security runs before streaming starts so blocks map to HTTP 400
    const [isAllowed, cleanedMessage] = security.checkInput(body.message);
    if (!isAllowed) {
      logger.warning("Request blocked by security", { thread_id: body.thread_id });
      metrics.recordRequest({ latencyMs: 0, error: true });
      throw new HttpError(400, "Your message was blocked by our security filters.");
    }

    res.status(200);
    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("X-Accel-Buffering", "no"); // disable proxy buffering (nginx)
    res.setHeader("Connection", "keep-alive");

    const timer = new RequestTimer().begin();

    // ── Cache hit → replay as one token + done ────────────────────────────
    const cached = cache.get(cleanedMessage, body.thread_id);
    if (cached != null) {
      metrics.recordRequest({ latencyMs: 0, cacheHit: true });
      res.write(sse("sources", { rag_sources: [] }));
      res.write(sse("token", { t: cached }));
      res.write(
        sse("done", {
          response: cached,
          thread_id: body.thread_id,
          model_used: "cache",
          cached: true,
          processing_time_ms: 0,
          rag_sources: [],
        }),
      );
      res.end();
      return;
    }

    // ── RAG retrieval + augmentation (graceful fallback) ──────────────────
    let augmentedMessage = cleanedMessage;
    let ragSources: RAGSource[] = [];
    const settings = getSettings();
    if (ragRetriever != null && settings.ragEnabled) {
      try {
        const retrieved = await ragRetriever.retrieve(
          cleanedMessage,
          null,
          body.rag_doc_filter,
        );
        const [aug, usedChunks] = ragContextBuilder!.buildPrompt(
          cleanedMessage,
          retrieved,
        );
        augmentedMessage = aug;
        ragSources = buildRagSources(usedChunks);
        metrics.recordRagRetrieval(usedChunks.length);
      } catch (exc) {
        logger.warning("RAG retrieval failed — falling back to bare query", {
          thread_id: body.thread_id,
          error: String(exc),
        });
        metrics.recordRagFallback();
        augmentedMessage = cleanedMessage;
      }
    }

    res.write(sse("sources", { rag_sources: ragSources }));

    // ── Stream agent tokens ───────────────────────────────────────────────
    let finalResponse = "";
    let modelUsed = "unknown";
    try {
      for await (const ev of agent.astream(augmentedMessage, body.thread_id)) {
        if (ev.type === "token") {
          res.write(sse("token", { t: ev.text }));
        } else {
          finalResponse = ev.response;
          modelUsed = ev.model_used;
        }
      }
    } catch (exc) {
      logger.error(`Agent streaming failed: ${exc}`, {
        thread_id: body.thread_id,
        error: String(exc),
      });
      metrics.recordProviderFailure();
      metrics.recordRequest({ latencyMs: 0, error: true });
      res.write(sse("error", { message: "An error occurred while processing your request." }));
      res.end();
      return;
    }

    // ── Output validation on the complete text ────────────────────────────
    const [validatedResponse] = security.checkOutput(finalResponse);

    if (validatedResponse !== "[Response blocked; potentially harmful content]") {
      try {
        cache.set(cleanedMessage, validatedResponse, body.thread_id);
      } catch (exc) {
        logger.warning("Cache write failed", {
          thread_id: body.thread_id,
          error: String(exc),
        });
      }
    }

    timer.end();
    metrics.recordRequest({
      latencyMs: timer.elapsedMs,
      inputTokens: estimateTokens(cleanedMessage),
      outputTokens: estimateTokens(validatedResponse),
      cacheHit: false,
    });
    logger.info("Streaming request completed", {
      thread_id: body.thread_id,
      model_used: modelUsed,
      latency_ms: Math.round(timer.elapsedMs * 100) / 100,
    });
    res.write(
      sse("done", {
        response: validatedResponse,
        thread_id: body.thread_id,
        model_used: modelUsed,
        cached: false,
        processing_time_ms: Math.round(timer.elapsedMs * 100) / 100,
        rag_sources: ragSources,
      }),
    );
    res.end();
  }),
);

// ── /ingest — admin endpoint for document ingestion ───────────────────────
// <<< RAG >>> Requires RAG_INGEST_API_KEY; endpoint is disabled until it is set,
//             so the vector store cannot be poisoned by anonymous callers.

app.post(
  "/ingest",
  wrap(async (req, res) => {
    const settings = getSettings();
    if (!settings.ragIngestApiKey) {
      throw new HttpError(
        503,
        "Ingestion disabled: RAG_INGEST_API_KEY is not configured.",
      );
    }
    if (!apiKeyMatches(req.header("x-api-key") ?? undefined, settings.ragIngestApiKey)) {
      throw new HttpError(401, "Invalid or missing API key.");
    }
    if (ragRetriever == null) {
      throw new HttpError(503, "RAG is not enabled or failed to initialise.");
    }

    const body = IngestRequestSchema.parse(req.body);

    const embedder = new LateChunkingEmbedder({
      ollamaBaseUrl: settings.ragOllamaUrl,
      modelName: settings.ragEmbedModel,
    });
    const pipeline = new DocumentIngestionPipeline({
      retriever: ragRetriever,
      embedder,
    });

    const result = await pipeline.ingestText(body.text, body.doc_id, body.metadata);

    logger.info("Ingest via API complete", {
      doc_id: result.doc_id,
      chunks_indexed: result.chunks_indexed,
      elapsed: result.elapsed_seconds,
    });

    res.status(201).json(result);
  }),
);

// ── Error handling middleware ───────────────────────────────────────────────

// Zod validation errors → 422 (mirrors FastAPI RequestValidationError)
// HttpError → mapped status; everything else → 500.
app.use(
  (err: unknown, req: Request, res: Response, _next: NextFunction): void => {
    if (err instanceof HttpError) {
      logger.warning("HTTP exception", {
        path: req.path,
        status_code: err.statusCode,
        detail: err.detail,
      });
      res
        .status(err.statusCode)
        .json(errorBody("http_error", err.detail, err.detail));
      return;
    }

    // Malformed JSON body (express.json) → 422 validation_error
    const bodyErr = err as { type?: string; statusCode?: number; status?: number };
    if (bodyErr?.type === "entity.parse.failed") {
      logger.warning("Request validation failed", { path: req.path });
      if (metrics) metrics.recordRequest({ latencyMs: 0, error: true });
      res
        .status(422)
        .json(
          errorBody(
            "validation_error",
            "Request validation failed.",
            "JSON decode error",
          ),
        );
      return;
    }

    // zod ParseError shape
    const anyErr = err as { name?: string; issues?: unknown; errors?: unknown };
    if (anyErr?.name === "ZodError") {
      const issues = anyErr.issues ?? anyErr.errors;
      logger.warning("Request validation failed", { path: req.path, errors: issues });
      if (metrics) metrics.recordRequest({ latencyMs: 0, error: true });
      res
        .status(422)
        .json(
          errorBody("validation_error", "Request validation failed.", JSON.stringify(issues)),
        );
      return;
    }

    logger.exception("Unhandled exception", { path: req.path, error: String(err) });
    if (metrics) metrics.recordRequest({ latencyMs: 0, error: true });
    res
      .status(500)
      .json(errorBody("internal_server_error", "An internal server error occurred."));
  },
);

// ── Bootstrap ─────────────────────────────────────────────────────────────

const PORT = parseInt(process.env.PORT ?? "8000", 10);

// Skip bootstrap under test runners (vitest sets VITEST); tests import `app`
// and inject components via setComponents() instead.
if (!process.env.VITEST) {
  startup()
    .then(() => {
    const server = app.listen(PORT, () => {
      logger.info(`Listening on port ${PORT}`);
    });

    const shutdown = () => {
      logger.info(
        "Shutting down...",
        metrics ? (metrics.summary as unknown as Record<string, unknown>) : {},
      );
      if (ragRetriever != null) ragRetriever.close();
      server.close(() => process.exit(0));
    };
    process.on("SIGTERM", shutdown);
    process.on("SIGINT", shutdown);
  })
    .catch((exc) => {
      logger.error(`Startup failed: ${exc}`, { error: String(exc) });
      process.exit(1);
    });
}

export { app };
