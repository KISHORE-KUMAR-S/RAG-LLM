import { getSettings } from "./config.js";
import { getLogger } from "./monitoring.js";
import { SecurityPipeline } from "./security/index.js";
import { ResponseCache } from "./cache.js";
import { MetricsCollector } from "./monitoring.js";
import { ProductionAgent } from "./agent.js";
import { LateChunkingEmbedder } from "./rag/embedder.js";
import { LanceRetriever } from "./rag/retriever.js";
import { ContextBuilder } from "./rag/contextBuilder.js";
import {
  setComponents,
  ragRetriever,
  logger,
} from "./state.js";

const VERSION = "1.0.0";

export async function startup(): Promise<void> {
  const settings = getSettings();

  logger.info("Starting production API...", {
    environment: settings.appEnv,
    primary_model: settings.primaryModel,
    rag_enabled: settings.ragEnabled,
    rag_embed_model: settings.ragEmbedModel,
    rag_db_path: settings.ragDbPath,
  });

  const security = new SecurityPipeline();
  const cache = new ResponseCache(settings.cacheTtlSeconds);
  const metrics = new MetricsCollector();
  const agent = new ProductionAgent();

  let ragRetrieverInstance: LanceRetriever | null = null;
  let ragContextBuilderInstance: ContextBuilder | null = null;

  if (settings.ragEnabled) {
    try {
      const embedder = new LateChunkingEmbedder({
        ollamaBaseUrl: settings.ragOllamaUrl,
        modelName: settings.ragEmbedModel,
      });
      ragRetrieverInstance = new LanceRetriever({
        dbPath: settings.ragDbPath,
        embedder,
        topK: settings.ragTopK,
        denseWeight: settings.ragDenseWeight,
      });
      await ragRetrieverInstance.connect();

      ragContextBuilderInstance = new ContextBuilder(
        settings.ragMaxContextChars,
        settings.ragMinScoreThreshold,
      );
      logger.info(`RAG initialised: ${await ragRetrieverInstance.count()} chunks in store`);
    } catch (exc) {
      logger.error(`RAG init failed — running without RAG: ${exc}`, {
        error: String(exc),
      });
      ragRetrieverInstance = null;
      ragContextBuilderInstance = null;
    }
  }

  setComponents({
    security,
    cache,
    metrics,
    agent,
    ragRetriever: ragRetrieverInstance,
    ragContextBuilder: ragContextBuilderInstance,
  });

  logger.info("All components initialised. Ready to serve requests.");
}
