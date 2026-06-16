/**
 * Live smoke test: ingest → retrieve (dense+FTS+RRF) → agent invoke.
 * Requires a running ollama with nomic-embed-text + llama3.2.
 * Run: `npx tsx scripts/smoke.ts`
 */
import { rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";

import { LateChunkingEmbedder } from "../src/rag/embedder.js";
import { LanceRetriever } from "../src/rag/retriever.js";
import { DocumentIngestionPipeline } from "../src/rag/ingestion.js";
import { ContextBuilder } from "../src/rag/contextBuilder.js";
import { ProductionAgent } from "../src/agent.js";

const SAMPLE = `LanceDB is an embedded vector database built on the Apache Arrow
columnar format. It stores vectors on disk and supports both approximate
nearest-neighbour search and full-text BM25 search in the same table.

Reciprocal Rank Fusion combines the ranked results of dense vector search and
sparse keyword search into a single ranking. The standard fusion constant k is
60, taken from the original RRF paper by Cormack and colleagues.`;

async function main() {
  const dbPath = path.join(os.tmpdir(), `lancedb_smoke_${Date.now()}`);
  const embedder = new LateChunkingEmbedder({
    ollamaBaseUrl: "http://localhost:11434",
    modelName: "nomic-embed-text",
  });
  const retriever = new LanceRetriever({ dbPath, embedder });
  await retriever.connect();

  // 1. Ingest
  const pipeline = new DocumentIngestionPipeline({ retriever, embedder });
  const ing = await pipeline.ingestText(SAMPLE, "smoke-doc", { source: "smoke" });
  console.log("[ingest]", JSON.stringify(ing));
  if (!ing.success) throw new Error("ingestion failed");

  // 2. Retrieve (hybrid)
  const retrieved = await retriever.retrieve("What fusion constant does RRF use?", 4);
  console.log(`[retrieve] ${retrieved.length} chunks`);
  for (const c of retrieved) {
    console.log(
      `   score=${c.score.toFixed(4)} dense=${c.dense_rank} sparse=${c.sparse_rank} ` +
        `:: ${c.text.slice(0, 60).replace(/\n/g, " ")}...`,
    );
  }
  if (retrieved.length === 0) throw new Error("no chunks retrieved");
  if (retrieved[0].sparse_rank == null && retrieved[0].dense_rank == null) {
    throw new Error("neither dense nor sparse produced results");
  }

  // 3. Build augmented prompt + run agent
  const [prompt] = new ContextBuilder(3500, 0.0).buildPrompt(
    "What fusion constant does RRF use?",
    retrieved,
  );
  const agent = new ProductionAgent();
  const result = await agent.invoke(prompt, "smoke-thread");
  console.log(`[agent] model=${result.model_used}`);
  console.log(`[agent] response: ${result.response.slice(0, 200)}`);
  if (!result.response) throw new Error("empty agent response");

  retriever.close();
  await rm(dbPath, { recursive: true, force: true });
  console.log("\nSMOKE TEST PASSED");
}

main().catch((e) => {
  console.error("SMOKE TEST FAILED:", e);
  process.exit(1);
});
