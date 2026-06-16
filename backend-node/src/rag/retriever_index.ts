import * as lancedb from "@lancedb/lancedb";

import { getLogger } from "../monitoring.js";
import { COL_TEXT, COL_EMBED } from "./retriever_types.js";

const logger = getLogger("rag.retriever");

export async function rebuildFtsIndex(table: lancedb.Table): Promise<boolean> {
  try {
    await table.createIndex(COL_TEXT, {
      config: lancedb.Index.fts(),
      replace: true,
    });
    logger.info("FTS index rebuilt");
    return true;
  } catch (exc) {
    logger.warning(`Could not build FTS index: ${exc}`);
    return false;
  }
}

export async function createAnnIndex(
  table: lancedb.Table,
  numPartitions = 256,
  numSubVectors = 96,
): Promise<void> {
  await table.createIndex(COL_EMBED, {
    config: lancedb.Index.ivfPq({
      distanceType: "cosine",
      numPartitions,
      numSubVectors,
    }),
    replace: true,
  });
  logger.info(
    `ANN index built (IVF-PQ, partitions=${numPartitions}, ` +
      `sub_vectors=${numSubVectors})`,
  );
}
