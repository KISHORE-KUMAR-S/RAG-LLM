from __future__ import annotations

import json
import logging

from app.rag.embedder import ChunkEmbedding
from app.rag.retriever_types import (
    _COL_ID, _COL_DOC_ID, _COL_TEXT, _COL_EMBED,
    _COL_START, _COL_END, _COL_TOKENS, _COL_META,
    _safe_doc_id, _chunk_id,
)
from app.rag.retriever_index import _rebuild_fts_index_on_table

logger = logging.getLogger("rag.retriever.ingest")


def add_chunks_to_table(table, chunks: list[ChunkEmbedding]) -> tuple[int, bool]:
    if not chunks:
        return 0, False

    rows = [
        {
            _COL_ID:     _chunk_id(c.doc_id, c.start_char, c.end_char),
            _COL_DOC_ID: c.doc_id,
            _COL_TEXT:   c.text,
            _COL_EMBED:  c.embedding,
            _COL_START:  c.start_char,
            _COL_END:    c.end_char,
            _COL_TOKENS: c.token_count,
            _COL_META:   json.dumps(c.metadata),
        }
        for c in chunks
    ]

    (
        table
        .merge_insert(_COL_ID)
        .when_matched_update_all()
        .when_not_matched_insert_all()
        .execute(rows)
    )

    fts_ok = _rebuild_fts_index_on_table(table)
    logger.info("Upserted %d chunks to LanceDB", len(chunks))
    return len(chunks), fts_ok


def delete_document_from_table(table, doc_id: str) -> tuple[int, bool]:
    doc_id = _safe_doc_id(doc_id)
    before = table.count_rows()
    table.delete(f"{_COL_DOC_ID} = '{doc_id}'")
    deleted = before - table.count_rows()
    fts_ok = False
    if deleted:
        fts_ok = _rebuild_fts_index_on_table(table)
    logger.info("Deleted %d chunks for doc '%s'", deleted, doc_id)
    return deleted, fts_ok
