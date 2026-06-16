import { Router } from "express";
import { rateLimit } from "express-rate-limit";

import { ChatRequestSchema, type ChatResponse } from "../models.js";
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
  wrap,
  parseRateLimit,
} from "../state.js";

const logger = getLogger("routes.chat");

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
  "/chat",
  limiter,
  wrap(async (req, res) => {
    const body = ChatRequestSchema.parse(req.body);
    const timer = new RequestTimer().begin();
    const securityNotes: string[] = [];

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

    let augmentedMessage = cleanedMessage;
    let ragSources: ReturnType<typeof buildRagSources> = [];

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

    const [validatedResponse, outputWarnings] = security.checkOutput(responseText);
    securityNotes.push(...outputWarnings);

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

export default router;
