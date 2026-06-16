import * as lancedb from "@lancedb/lancedb";

import { getLogger } from "../monitoring.js";
import {
  COL_ID,
  COL_TEXT,
  COL_DOC_ID,
  COL_START,
  COL_END,
  COL_TOKENS,
  COL_META,
  COL_EMBED,
  type SearchRow,
  type FusedRow,
} from "./retriever_types.js";

const logger = getLogger("rag.retriever");

export async function denseSearch(
  table: lancedb.Table,
  queryVec: number[],
  n: number,
  docIdFilter: string | null,
  nprobes: number,
  refineFactor: number,
): Promise<SearchRow[]> {
  let q = table
    .vectorSearch(queryVec)
    .column(COL_EMBED)
    .distanceType("cosine")
    .nprobes(nprobes)
    .refineFactor(refineFactor)
    .limit(n);
  if (docIdFilter) {
    q = q.where(`${COL_DOC_ID} = '${docIdFilter}'`);
  }

  const rows = (await q.toArray()) as Record<string, unknown>[];
  return rows.map((r) => ({
    [COL_ID]: r[COL_ID] as string,
    [COL_TEXT]: r[COL_TEXT] as string,
    [COL_DOC_ID]: r[COL_DOC_ID] as string,
    [COL_START]: r[COL_START] as number,
    [COL_END]: r[COL_END] as number,
    [COL_TOKENS]: r[COL_TOKENS] as number,
    [COL_META]: r[COL_META] as string,
    score: 1.0 - Number(r["_distance"] ?? 1.0),
    source: "dense",
  }));
}

export async function sparseSearch(
  table: lancedb.Table,
  query: string,
  n: number,
  docIdFilter: string | null,
  ftsIndexBuilt: boolean,
): Promise<SearchRow[]> {
  if (!ftsIndexBuilt) {
    logger.info("FTS index not built — skipping sparse search");
    return [];
  }
  try {
    let q = table.query().fullTextSearch(query).limit(n);
    if (docIdFilter) {
      q = q.where(`${COL_DOC_ID} = '${docIdFilter}'`);
    }
    const rows = (await q.toArray()) as Record<string, unknown>[];
    return rows.map((r) => ({
      [COL_ID]: r[COL_ID] as string,
      [COL_TEXT]: r[COL_TEXT] as string,
      [COL_DOC_ID]: r[COL_DOC_ID] as string,
      [COL_START]: r[COL_START] as number,
      [COL_END]: r[COL_END] as number,
      [COL_TOKENS]: r[COL_TOKENS] as number,
      [COL_META]: r[COL_META] as string,
      score: Number(r["_score"] ?? 0.0),
      source: "sparse",
    }));
  } catch (exc) {
    logger.warning(`FTS search failed (${exc}) — dense-only fallback`);
    return [];
  }
}

export function rrfFuse(
  dense: SearchRow[],
  sparse: SearchRow[],
  denseWeight: number,
  sparseWeight: number,
  rrfK: number,
): FusedRow[] {
  const rrfScores = new Map<string, number>();
  const denseRanks = new Map<string, number>();
  const sparseRanks = new Map<string, number>();
  const store = new Map<string, SearchRow>();

  dense.forEach((item, idx) => {
    const rank = idx + 1;
    const uid = item[COL_ID];
    rrfScores.set(
      uid,
      (rrfScores.get(uid) ?? 0) + denseWeight / (rank + rrfK),
    );
    denseRanks.set(uid, rank);
    store.set(uid, item);
  });

  sparse.forEach((item, idx) => {
    const rank = idx + 1;
    const uid = item[COL_ID];
    rrfScores.set(
      uid,
      (rrfScores.get(uid) ?? 0) + sparseWeight / (rank + rrfK),
    );
    sparseRanks.set(uid, rank);
    if (!store.has(uid)) store.set(uid, item);
  });

  const ranked = [...rrfScores.entries()].sort((a, b) => b[1] - a[1]);

  return ranked.map(([uid, rrfScore]) => ({
    ...(store.get(uid) as SearchRow),
    rrf_score: rrfScore,
    dense_rank: denseRanks.get(uid) ?? null,
    sparse_rank: sparseRanks.get(uid) ?? null,
  }));
}
