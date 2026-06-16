import * as lancedb from "@lancedb/lancedb";
import { makeArrowTable } from "@lancedb/lancedb";
import {
  Schema,
  Field,
  Utf8,
  Float32,
  Int32,
  FixedSizeList,
} from "apache-arrow";

import { getLogger } from "../monitoring.js";
import { LateChunkingEmbedder, type ChunkEmbedding } from "./embedder.js";
import {
  COL_ID,
  COL_DOC_ID,
  COL_TEXT,
  COL_EMBED,
  COL_START,
  COL_END,
  COL_TOKENS,
  COL_META,
  type RetrievedChunk,
  safeDocId,
  chunkId,
  toRetrieved,
} from "./retriever_types.js";
import { denseSearch, sparseSearch, rrfFuse } from "./retriever_search.js";
import { rebuildFtsIndex, createAnnIndex } from "./retriever_index.js";

const logger = getLogger("rag.retriever");

export class LanceRetriever {
  static readonly TABLE_NAME = "chunks";

  private readonly dbPath: string;
  private readonly embedder: LateChunkingEmbedder;
  private readonly topK: number;
  private readonly denseWeight: number;
  private readonly sparseWeight: number;
  private readonly rrfK: number;
  private readonly nprobes: number;
  private readonly refineFactor: number;

  private db: lancedb.Connection | null = null;
  private table: lancedb.Table | null = null;
  private schema: Schema | null = null;
  private ftsIndexBuilt = false;

  constructor(opts?: {
    dbPath?: string;
    embedder?: LateChunkingEmbedder;
    topK?: number;
    denseWeight?: number;
    rrfK?: number;
    nprobes?: number;
    refineFactor?: number;
  }) {
    this.dbPath = opts?.dbPath ?? "./lancedb_data";
    this.embedder = opts?.embedder ?? new LateChunkingEmbedder();
    this.topK = opts?.topK ?? 6;
    this.denseWeight = opts?.denseWeight ?? 0.7;
    this.sparseWeight = 1.0 - this.denseWeight;
    this.rrfK = opts?.rrfK ?? 60;
    this.nprobes = opts?.nprobes ?? 20;
    this.refineFactor = opts?.refineFactor ?? 10;
  }

  async connect(): Promise<void> {
    this.db = await lancedb.connect(this.dbPath);

    const schema = (this.schema = new Schema([
      new Field(COL_ID, new Utf8(), true),
      new Field(COL_DOC_ID, new Utf8(), true),
      new Field(COL_TEXT, new Utf8(), true),
      new Field(
        COL_EMBED,
        new FixedSizeList(768, new Field("item", new Float32(), true)),
        true,
      ),
      new Field(COL_START, new Int32(), true),
      new Field(COL_END, new Int32(), true),
      new Field(COL_TOKENS, new Int32(), true),
      new Field(COL_META, new Utf8(), true),
    ]));

    const names = await this.db.tableNames();
    if (names.includes(LanceRetriever.TABLE_NAME)) {
      this.table = await this.db.openTable(LanceRetriever.TABLE_NAME);
      this.schema = await this.table.schema();
      this.ftsIndexBuilt = true;
      logger.info(
        `Opened existing LanceDB table '${LanceRetriever.TABLE_NAME}' ` +
          `(${await this.table.countRows()} rows)`,
      );
    } else {
      this.table = await this.db.createEmptyTable(
        LanceRetriever.TABLE_NAME,
        schema,
        { mode: "create" },
      );
      logger.info(`Created new LanceDB table '${LanceRetriever.TABLE_NAME}'`);
    }
  }

  close(): void {
    this.table = null;
    this.db = null;
  }

  async addChunks(chunks: ChunkEmbedding[]): Promise<number> {
    const table = this.assertConnected();
    if (!chunks.length) return 0;

    const rows = chunks.map((c) => ({
      [COL_ID]: chunkId(c.doc_id, c.start_char, c.end_char),
      [COL_DOC_ID]: c.doc_id,
      [COL_TEXT]: c.text,
      [COL_EMBED]: c.embedding,
      [COL_START]: c.start_char,
      [COL_END]: c.end_char,
      [COL_TOKENS]: c.token_count,
      [COL_META]: JSON.stringify(c.metadata),
    }));

    const data = makeArrowTable(rows, { schema: this.schema ?? undefined });

    await table
      .mergeInsert(COL_ID)
      .whenMatchedUpdateAll()
      .whenNotMatchedInsertAll()
      .execute(data);

    this.ftsIndexBuilt = await rebuildFtsIndex(table);
    logger.info(`Upserted ${chunks.length} chunks to LanceDB`);
    return chunks.length;
  }

  async deleteDocument(docId: string): Promise<number> {
    const table = this.assertConnected();
    docId = safeDocId(docId);
    const before = await table.countRows();
    await table.delete(`${COL_DOC_ID} = '${docId}'`);
    const deleted = before - (await table.countRows());
    if (deleted) this.ftsIndexBuilt = await rebuildFtsIndex(table);
    logger.info(`Deleted ${deleted} chunks for doc '${docId}'`);
    return deleted;
  }

  async count(): Promise<number> {
    if (this.table == null) return 0;
    return this.table.countRows();
  }

  async retrieve(
    query: string,
    topK?: number | null,
    docIdFilter?: string | null,
  ): Promise<RetrievedChunk[]> {
    const table = this.assertConnected();
    const k = topK || this.topK;
    if (docIdFilter) docIdFilter = safeDocId(docIdFilter);

    if ((await table.countRows()) === 0) {
      logger.warning("RAG table is empty — returning no context");
      return [];
    }

    const queryVec = await this.embedder.embedQuery(query);

    const dense = await denseSearch(
      table, queryVec, k * 3, docIdFilter ?? null,
      this.nprobes, this.refineFactor,
    );
    const sparse = await sparseSearch(
      table, query, k * 3, docIdFilter ?? null, this.ftsIndexBuilt,
    );
    const fused = rrfFuse(dense, sparse, this.denseWeight, this.sparseWeight, this.rrfK);

    return fused.slice(0, k).map(toRetrieved);
  }

  async createAnnIndex(numPartitions = 256, numSubVectors = 96): Promise<void> {
    return createAnnIndex(this.assertConnected(), numPartitions, numSubVectors);
  }

  get rawTable(): lancedb.Table {
    return this.assertConnected();
  }

  private assertConnected(): lancedb.Table {
    if (this.table == null) {
      throw new Error(
        "LanceRetriever.connect() must be called before use. " +
          "Ensure it is invoked at startup.",
      );
    }
    return this.table;
  }
}
