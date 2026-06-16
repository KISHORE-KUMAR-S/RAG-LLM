import express, { type Request, type Response, type NextFunction } from "express";
import cors from "cors";
import helmet from "helmet";

import { getSettings } from "./config.js";
import { errorBody, HttpError, metrics, logger } from "./state.js";
import healthRouter from "./routes/health.js";
import adminRouter from "./routes/admin.js";
import chatRouter from "./routes/chat.js";
import streamRouter from "./routes/stream.js";
import ingestRouter from "./routes/ingest.js";

const VERSION = "1.0.0";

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
      ingest: "/ingest",
    },
  });
});

app.use(healthRouter);
app.use(adminRouter);
app.use(chatRouter);
app.use(streamRouter);
app.use(ingestRouter);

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

export { app };
