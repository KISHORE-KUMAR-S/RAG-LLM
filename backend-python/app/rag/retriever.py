from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from app.rag.embedder import ChunkEmbedding, LateChunkingEmbedder
from app.rag.retriever_types import RetrievedChunk
from app.rag.retriever_search import hybrid_retrieve
from app.rag.retriever_ingest import add_chunks_to_table, delete_document_from_table
from app.rag.retriever_index import _rebuild_fts_index_on_table, create_ann_index_on_table

logger = logging.getLogger("rag.retriever")

TABLE_NAME = "chunks"


class LanceRetriever:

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

    def connect(self) -> None:
        try:
            import lancedb
            import pyarrow as pa
        except ImportError as exc:
            raise RuntimeError(
                "LanceDB and PyArrow are required. "
                "Run: uv add lancedb pyarrow"
            ) from exc

        from app.rag.retriever_types import (
            _COL_ID, _COL_DOC_ID, _COL_TEXT, _COL_EMBED,
            _COL_START, _COL_END, _COL_TOKENS, _COL_META,
        )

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

        if TABLE_NAME in self._db.table_names():
            self._table = self._db.open_table(TABLE_NAME)
            self._fts_index_built = True
            logger.info(
                "Opened existing LanceDB table '%s' (%d rows)",
                TABLE_NAME,
                self._table.count_rows(),
            )
        else:
            self._table = self._db.create_table(
                TABLE_NAME, schema=schema, mode="create"
            )
            logger.info("Created new LanceDB table '%s'", TABLE_NAME)

    def close(self) -> None:
        self._table = None
        self._db    = None

    def _assert_connected(self) -> None:
        if self._table is None:
            raise RuntimeError(
                "LanceRetriever.connect() must be called before use. "
                "Ensure it is invoked inside lifespan()."
            )

    @property
    def raw_table(self):
        return self._table

    def count(self) -> int:
        if self._table is None:
            return 0
        return self._table.count_rows()

    def add_chunks(self, chunks: list[ChunkEmbedding]) -> int:
        self._assert_connected()
        n, fts_ok = add_chunks_to_table(self._table, chunks)
        self._fts_index_built = fts_ok
        return n

    def delete_document(self, doc_id: str) -> int:
        self._assert_connected()
        n, fts_ok = delete_document_from_table(self._table, doc_id)
        if n:
            self._fts_index_built = fts_ok
        return n

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        doc_id_filter: Optional[str] = None,
    ) -> list[RetrievedChunk]:
        self._assert_connected()
        return hybrid_retrieve(
            table=self._table,
            embedder=self._embedder,
            query=query,
            top_k=top_k or self._top_k,
            nprobes=self._nprobes,
            refine_factor=self._refine_factor,
            rrf_k=self._rrf_k,
            dense_weight=self._dense_weight,
            sparse_weight=self._sparse_weight,
            fts_index_built=self._fts_index_built,
            doc_id_filter=doc_id_filter,
        )

    def _rebuild_fts_index(self) -> None:
        self._assert_connected()
        self._fts_index_built = _rebuild_fts_index_on_table(self._table)

    def create_ann_index(
        self,
        num_partitions: int = 256,
        num_sub_vectors: int = 96,
    ) -> None:
        self._assert_connected()
        create_ann_index_on_table(self._table, num_partitions, num_sub_vectors)
