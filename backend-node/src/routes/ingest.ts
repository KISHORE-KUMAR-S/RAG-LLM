import { Router } from "express";

import { IngestRequestSchema } from "../models.js";
import { getSettings } from "../config.js";
import { getLogger } from "../monitoring.js";
import { LateChunkingEmbedder } from "../rag/embedder.js";
import { DocumentIngestionPipeline } from "../rag/ingestion.js";
import {
  HttpError,
  errorBody,
  apiKeyMatches,
  ragRetriever,
  wrap,
} from "../state.js";

const logger = getLogger("routes.ingest");

const router = Router();

router.post(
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

export default router;
