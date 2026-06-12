"""
app/rag/retriever.py

LanceDB-backed retriever with hybrid search (dense ANN + BM25 FTS) fused
via Reciprocal Rank Fusion (RRF).

Why LanceDB over ChromaDB:
  - Embedded, no separate server process
  - Native Arrow columnar storage — zero-copy reads, fast filters
  - Built-in FTS index on the same table (no Redis/Elasticsearch needed)
  - IVF-PQ ANN index scales to 10M+ vectors on a single node
  - Persistent on disk; survives API restarts

Install:
    uv add lancedb pyarrow
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from app.rag.embedder import ChunkEmbedding, LateChunkingEmbedder

logger = logging.getLogger("rag.retriever")

# LanceDB table schema column names — centralised to avoid magic strings
_COL_ID       = "id"
_COL_DOC_ID   = "doc_id"
_COL_TEXT     = "text"
_COL_EMBED    = "embedding"
_COL_START    = "start_char"
_COL_END      = "end_char"
_COL_TOKENS   = "token_count"
_COL_META     = "metadata_json"


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    start_char: int
    end_char: int
    score: float                    # final RRF score
    dense_rank: Optional[int]       # rank in ANN results (None if not in top-k)
    sparse_rank: Optional[int]      # rank in BM25 results (None if not in top-k)
    metadata: dict


class LanceRetriever:
    """
    Manages a LanceDB table and runs hybrid retrieval against it.

    Lifecycle (must be called in this order):
        retriever = LanceRetriever(...)
        retriever.connect()          # call once at startup inside lifespan()
        ...use...
        retriever.close()            # call at shutdown inside lifespan()

    Thread-safety:
        LanceDB connections are NOT thread-safe. Each retriever instance
        owns exactly one connection. FastAPI's lifespan pattern creates one
        instance per process, which is correct.
    """

    TABLE_NAME = "chunks"

    def __init__(
        self,
        db_path: str = "./lancedb_data",
        embedder: Optional[LateChunkingEmbedder] = None,
        top_k: int = 6,
        dense_weight: float = 0.7,
        rrf_k: int = 60,
        nprobes: int = 20,
        refine_factor: int = 10,
    ) -> None:
        self._db_path       = Path(db_path)
        self._embedder      = embedder or LateChunkingEmbedder()
        self._top_k         = top_k
        self._dense_weight  = dense_weight
        self._sparse_weight = 1.0 - dense_weight
        self._rrf_k         = rrf_k
        self._nprobes       = nprobes
        self._refine_factor = refine_factor

        self._db              = None
        self._table           = None
        self._fts_index_built = False

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def connect(self) -> None:
        """Open or create the LanceDB database and table. Call once at startup."""
        try:
            import lancedb      # type: ignore
            import pyarrow as pa  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "LanceDB and PyArrow are required. "
                "Run: uv add lancedb pyarrow"
            ) from exc

        self._db_path.mkdir(parents=True, exist_ok=True)
        self._db = lancedb.connect(str(self._db_path))

        schema = pa.schema([
            pa.field(_COL_ID,     pa.string()),
            pa.field(_COL_DOC_ID, pa.string()),
            pa.field(_COL_TEXT,   pa.string()),
            pa.field(_COL_EMBED,  pa.list_(pa.float32(), 768)),
            pa.field(_COL_START,  pa.int32()),
            pa.field(_COL_END,    pa.int32()),
            pa.field(_COL_TOKENS, pa.int32()),
            pa.field(_COL_META,   pa.string()),
        ])

        if self.TABLE_NAME in self._db.table_names():
            self._table = self._db.open_table(self.TABLE_NAME)
            self._fts_index_built = True    # assume index persisted from prior run
            logger.info(
                "Opened existing LanceDB table '%s' (%d rows)",
                self.TABLE_NAME,
                self._table.count_rows(),
            )
        else:
            self._table = self._db.create_table(
                self.TABLE_NAME, schema=schema, mode="create"
            )
            logger.info("Created new LanceDB table '%s'", self.TABLE_NAME)

    def close(self) -> None:
        """Release resources. Call at shutdown."""
        self._table = None
        self._db    = None

    # ── Ingestion ──────────────────────────────────────────────────────────────

    def add_chunks(self, chunks: list[ChunkEmbedding]) -> int:
        """
        Upsert chunks into LanceDB. Returns number of chunks written.
        Safe to call repeatedly — existing ids are overwritten via merge.
        """
        self._assert_connected()
        if not chunks:
            return 0

        rows = [
            {
                _COL_ID:     _chunk_id(c.doc_id, c.start_char, c.end_char),
                _COL_DOC_ID: c.doc_id,
                _COL_TEXT:   c.text,
                _COL_EMBED:  c.embedding,       # list[float], length 768
                _COL_START:  c.start_char,
                _COL_END:    c.end_char,
                _COL_TOKENS: c.token_count,
                _COL_META:   json.dumps(c.metadata),
            }
            for c in chunks
        ]

        (
            self._table
            .merge_insert(_COL_ID)
            .when_matched_update_all()
            .when_not_matched_insert_all()
            .execute(rows)
        )

        self._rebuild_fts_index()
        logger.info("Upserted %d chunks to LanceDB", len(chunks))
        return len(chunks)

    def delete_document(self, doc_id: str) -> int:
        """Remove all chunks for a given doc_id. Returns rows deleted."""
        self._assert_connected()
        doc_id = _safe_doc_id(doc_id)
        before = self._table.count_rows()
        self._table.delete(f"{_COL_DOC_ID} = '{doc_id}'")
        deleted = before - self._table.count_rows()
        if deleted:
            self._rebuild_fts_index()
        logger.info("Deleted %d chunks for doc '%s'", deleted, doc_id)
        return deleted

    def count(self) -> int:
        """Return total number of chunks stored."""
        if self._table is None:
            return 0
        return self._table.count_rows()

    # ── Retrieval ──────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        doc_id_filter: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        """
        Hybrid retrieval: dense ANN + BM25 FTS, fused with RRF.

        Args:
            query:          Natural-language question from the user.
            top_k:          Override default result count.
            doc_id_filter:  If set, only return chunks from this document.

        Returns:
            List of RetrievedChunk sorted by descending RRF score.
        """
        self._assert_connected()
        k = top_k or self._top_k
        if doc_id_filter:
            doc_id_filter = _safe_doc_id(doc_id_filter)

        if self._table.count_rows() == 0:
            logger.warning("RAG table is empty — returning no context")
            return []

        query_vec = self._embedder.embed_query(query)

        dense_results  = self._dense_search(query_vec, k * 3, doc_id_filter)
        sparse_results = self._sparse_search(query,    k * 3, doc_id_filter)
        fused          = self._rrf_fuse(dense_results, sparse_results)

        return [_to_retrieved(r) for r in fused[:k]]

    # ── Search backends ────────────────────────────────────────────────────────

    def _dense_search(
        self,
        query_vec: np.ndarray,
        n: int,
        doc_id_filter: Optional[str],
    ) -> list[dict]:
        q = (
            self._table
            .search(query_vec.tolist(), vector_column_name=_COL_EMBED)
            .metric("cosine")
            .nprobes(self._nprobes)
            .refine_factor(self._refine_factor)
            .limit(n)
        )
        if doc_id_filter:
            q = q.where(f"{_COL_DOC_ID} = '{doc_id_filter}'", prefilter=True)

        return [
            {
                _COL_ID:     r[_COL_ID],
                _COL_TEXT:   r[_COL_TEXT],
                _COL_DOC_ID: r[_COL_DOC_ID],
                _COL_START:  r[_COL_START],
                _COL_END:    r[_COL_END],
                _COL_TOKENS: r[_COL_TOKENS],
                _COL_META:   r[_COL_META],
                # LanceDB cosine distance ∈ [0, 2]; convert to similarity ∈ [-1, 1]
                "score":     1.0 - float(r.get("_distance", 1.0)),
                "source":    "dense",
            }
            for r in q.to_list()
        ]

    def _sparse_search(
        self,
        query: str,
        n: int,
        doc_id_filter: Optional[str],
    ) -> list[dict]:
        """LanceDB full-text search (BM25). Falls back silently if index missing."""
        if not self._fts_index_built:
            logger.debug("FTS index not built — skipping sparse search")
            return []

        try:
            q = (
                self._table
                .search(query, query_type="fts")
                .limit(n)
            )
            if doc_id_filter:
                q = q.where(f"{_COL_DOC_ID} = '{doc_id_filter}'", prefilter=True)

            return [
                {
                    _COL_ID:     r[_COL_ID],
                    _COL_TEXT:   r[_COL_TEXT],
                    _COL_DOC_ID: r[_COL_DOC_ID],
                    _COL_START:  r[_COL_START],
                    _COL_END:    r[_COL_END],
                    _COL_TOKENS: r[_COL_TOKENS],
                    _COL_META:   r[_COL_META],
                    "score":     float(r.get("_score", 0.0)),
                    "source":    "sparse",
                }
                for r in q.to_list()
            ]
        except Exception as exc:
            logger.warning("FTS search failed (%s) — dense-only fallback", exc)
            return []

    # ── RRF fusion ─────────────────────────────────────────────────────────────

    def _rrf_fuse(
        self,
        dense: list[dict],
        sparse: list[dict],
    ) -> list[dict]:
        """
        Reciprocal Rank Fusion:
            score = Σ_r  weight_r / (rank_r + k)

        k=60 dampens the influence of very high ranks and is the standard
        default from the original RRF paper (Cormack et al., 2009).
        """
        rrf_scores:   dict[str, float] = defaultdict(float)
        dense_ranks:  dict[str, int]   = {}
        sparse_ranks: dict[str, int]   = {}
        store:        dict[str, dict]  = {}

        for rank, item in enumerate(dense, start=1):
            uid = item[_COL_ID]
            rrf_scores[uid]  += self._dense_weight / (rank + self._rrf_k)
            dense_ranks[uid]  = rank
            store[uid]        = item

        for rank, item in enumerate(sparse, start=1):
            uid = item[_COL_ID]
            rrf_scores[uid]  += self._sparse_weight / (rank + self._rrf_k)
            sparse_ranks[uid] = rank
            if uid not in store:
                store[uid] = item

        ranked = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

        return [
            {
                **store[uid],
                "rrf_score":   rrf_score,
                "dense_rank":  dense_ranks.get(uid),
                "sparse_rank": sparse_ranks.get(uid),
            }
            for uid, rrf_score in ranked
        ]

    # ── Index management ───────────────────────────────────────────────────────

    def _rebuild_fts_index(self) -> None:
        """
        (Re)build the FTS index on the text column.
        Called automatically after every add_chunks / delete_document.
        For tables with millions of rows, move this to a scheduled background job.
        """
        try:
            self._table.create_fts_index(_COL_TEXT, replace=True)
            self._fts_index_built = True
            logger.debug("FTS index rebuilt")
        except Exception as exc:
            logger.warning("Could not build FTS index: %s", exc)
            self._fts_index_built = False

    def create_ann_index(
        self,
        num_partitions: int = 256,
        num_sub_vectors: int = 96,
    ) -> None:
        """
        Build an IVF-PQ ANN index for fast vector search at scale.
        Only call this once you have > ~5 000 rows — it hurts small tables.

        Usage (run from a script after bulk ingestion):
            retriever.create_ann_index()
        """
        self._assert_connected()
        self._table.create_index(
            metric="cosine",
            vector_column_name=_COL_EMBED,
            num_partitions=num_partitions,
            num_sub_vectors=num_sub_vectors,
            replace=True,
        )
        logger.info(
            "ANN index built (IVF-PQ, partitions=%d, sub_vectors=%d)",
            num_partitions,
            num_sub_vectors,
        )

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _assert_connected(self) -> None:
        if self._table is None:
            raise RuntimeError(
                "LanceRetriever.connect() must be called before use. "
                "Ensure it is invoked inside lifespan()."
            )


# ── Module-level helpers ───────────────────────────────────────────────────────

_DOC_ID_RE = re.compile(r"^[\w .-]+$")


def _safe_doc_id(doc_id: str) -> str:
    """Reject doc_ids that could break out of the SQL-style where clause."""
    if not _DOC_ID_RE.match(doc_id):
        raise ValueError(f"Invalid doc_id: {doc_id!r}")
    return doc_id


def _chunk_id(doc_id: str, start: int, end: int) -> str:
    return hashlib.md5(f"{doc_id}:{start}:{end}".encode()).hexdigest()


def _to_retrieved(raw: dict) -> RetrievedChunk:
    return RetrievedChunk(
        text=raw[_COL_TEXT],
        doc_id=raw[_COL_DOC_ID],
        start_char=raw[_COL_START],
        end_char=raw[_COL_END],
        score=raw["rrf_score"],
        dense_rank=raw.get("dense_rank"),
        sparse_rank=raw.get("sparse_rank"),
        metadata=json.loads(raw.get(_COL_META, "{}")),
    )