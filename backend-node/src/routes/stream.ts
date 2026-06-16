import { Router } from "express";
import { rateLimit } from "express-rate-limit";

import { ChatRequestSchema, type RAGSource } from "../models.js";
import { getSettings } from "../config.js";
import { RequestTimer, getLogger } from "../monitoring.js";
import {
  security,
  cache,
  metrics,
  agent,
  ragRetriever,
  ragContextBuilder,
  HttpError,
  errorBody,
  estimateTokens,
  buildRagSources,
  sse,
  wrap,
  parseRateLimit,
} from "../state.js";

const logger = getLogger("routes.stream");

const { windowMs, limit } = parseRateLimit(getSettings().rateLimit);
const limiter = rateLimit({
  windowMs,
  limit,
  standardHeaders: true,
  legacyHeaders: false,
  handler: (req, res) => {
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

const router = Router();

router.post(
  "/chat/stream",
  limiter,
  wrap(async (req, res) => {
    const body = ChatRequestSchema.parse(req.body);

    const [isAllowed, cleanedMessage] = security.checkInput(body.message);
    if (!isAllowed) {
      logger.warning("Request blocked by security", { thread_id: body.thread_id });
      metrics.recordRequest({ latencyMs: 0, error: true });
      throw new HttpError(400, "Your message was blocked by our security filters.");
    }

    res.status(200);
    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("X-Accel-Buffering", "no");
    res.setHeader("Connection", "keep-alive");

    const timer = new RequestTimer().begin();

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

export default router;
