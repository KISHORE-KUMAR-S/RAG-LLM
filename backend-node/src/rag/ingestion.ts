/**
 * Ingestion pipeline: document → chunks → late-chunk embeddings → vector store.
 * Run this offline or as a background task; never in the request path.
 */
import { randomUUID } from "node:crypto";
import { readFile } from "node:fs/promises";
import path from "node:path";

import { SemanticChunker } from "./chunker.js";
import { LateChunkingEmbedder } from "./embedder.js";
import { LanceRetriever } from "./retriever.js";
import { getLogger } from "../monitoring.js";

const logger = getLogger("rag.ingestion");

export interface IngestionResult {
  doc_id: string;
  chunks_indexed: number;
  elapsed_seconds: number;
  success: boolean;
  errors: string[];
}

export class DocumentIngestionPipeline {
  private readonly retriever: LanceRetriever;
  private readonly chunker: SemanticChunker;
  private readonly embedder: LateChunkingEmbedder;

  constructor(opts: {
    retriever: LanceRetriever;
    chunker?: SemanticChunker;
    embedder?: LateChunkingEmbedder;
  }) {
    this.retriever = opts.retriever;
    this.chunker = opts.chunker ?? new SemanticChunker();
    this.embedder = opts.embedder ?? new LateChunkingEmbedder();
  }

  /** Returns ingestion result with metadata. */
  async ingestText(
    text: string,
    docId?: string | null,
    metadata: Record<string, unknown> = {},
  ): Promise<IngestionResult> {
    const id = docId || randomUUID();
    const errors: string[] = [];
    const start = performance.now();

    try {
      const boundaries = this.chunker.findBoundaries(text);
      logger.info(`Found ${boundaries.length} chunk boundaries for doc ${id}`);

      const chunks = await this.embedder.embedDocumentWithChunks(
        text,
        boundaries,
        id,
        metadata,
      );

      await this.retriever.addChunks(chunks);
      return {
        doc_id: id,
        chunks_indexed: chunks.length,
        elapsed_seconds: (performance.now() - start) / 1000,
        success: true,
        errors,
      };
    } catch (e) {
      errors.push(String(e));
      return {
        doc_id: id,
        chunks_indexed: 0,
        elapsed_seconds: (performance.now() - start) / 1000,
        success: false,
        errors,
      };
    }
  }

  async ingestFile(
    filePath: string,
    metadata: Record<string, unknown> = {},
  ): Promise<IngestionResult> {
    const text = await readFile(filePath, "utf-8");
    return this.ingestText(text, path.parse(filePath).name, {
      source_file: filePath,
      ...metadata,
    });
  }
}
