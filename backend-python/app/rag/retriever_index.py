from __future__ import annotations

import logging

from app.rag.retriever_types import _COL_TEXT, _COL_EMBED

logger = logging.getLogger("rag.retriever.index")


def _rebuild_fts_index_on_table(table) -> bool:
    try:
        table.create_fts_index(_COL_TEXT, replace=True)
        logger.debug("FTS index rebuilt")
        return True
    except Exception as exc:
        logger.warning("Could not build FTS index: %s", exc)
        return False


def create_ann_index_on_table(
    table,
    num_partitions: int = 256,
    num_sub_vectors: int = 96,
) -> None:
    table.create_index(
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
