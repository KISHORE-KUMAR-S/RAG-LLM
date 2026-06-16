from __future__ import annotations

import logging
from collections import defaultdict
from typing import Optional

import numpy as np

from app.rag.retriever_types import (
    _COL_ID, _COL_TEXT, _COL_DOC_ID, _COL_START, _COL_END,
    _COL_TOKENS, _COL_META, _COL_EMBED,
    _safe_doc_id, _to_retrieved,
)

logger = logging.getLogger("rag.retriever.search")


def _dense_search(
    table, query_vec: np.ndarray, n: int, doc_id_filter: Optional[str],
    nprobes: int, refine_factor: int,
) -> list[dict]:
    q = (
        table
        .search(query_vec.tolist(), vector_column_name=_COL_EMBED)
        .metric("cosine")
        .nprobes(nprobes)
        .refine_factor(refine_factor)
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
            "score":     1.0 - float(r.get("_distance", 1.0)),
            "source":    "dense",
        }
        for r in q.to_list()
    ]


def _sparse_search(
    table, query: str, n: int, doc_id_filter: Optional[str],
    fts_index_built: bool,
) -> list[dict]:
    if not fts_index_built:
        logger.debug("FTS index not built — skipping sparse search")
        return []

    try:
        q = (
            table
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


def _rrf_fuse(
    dense: list[dict], sparse: list[dict],
    dense_weight: float, sparse_weight: float, rrf_k: int,
) -> list[dict]:
    rrf_scores:   dict[str, float] = defaultdict(float)
    dense_ranks:  dict[str, int]   = {}
    sparse_ranks: dict[str, int]   = {}
    store:        dict[str, dict]  = {}

    for rank, item in enumerate(dense, start=1):
        uid = item[_COL_ID]
        rrf_scores[uid]  += dense_weight / (rank + rrf_k)
        dense_ranks[uid]  = rank
        store[uid]        = item

    for rank, item in enumerate(sparse, start=1):
        uid = item[_COL_ID]
        rrf_scores[uid]  += sparse_weight / (rank + rrf_k)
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


def hybrid_retrieve(
    table, embedder, query: str,
    top_k: int, nprobes: int, refine_factor: int,
    rrf_k: int, dense_weight: float, sparse_weight: float,
    fts_index_built: bool,
    doc_id_filter: Optional[str] = None,
):
    k = top_k
    if doc_id_filter:
        doc_id_filter = _safe_doc_id(doc_id_filter)

    if table.count_rows() == 0:
        logger.warning("RAG table is empty — returning no context")
        return []

    query_vec = embedder.embed_query(query)

    dense_results  = _dense_search(table, query_vec, k * 3, doc_id_filter, nprobes, refine_factor)
    sparse_results = _sparse_search(table, query, k * 3, doc_id_filter, fts_index_built)
    fused          = _rrf_fuse(dense_results, sparse_results, dense_weight, sparse_weight, rrf_k)

    return [_to_retrieved(r) for r in fused[:k]]
