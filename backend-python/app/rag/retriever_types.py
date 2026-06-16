from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Optional


_COL_ID = "id"
_COL_DOC_ID = "doc_id"
_COL_TEXT = "text"
_COL_EMBED = "embedding"
_COL_START = "start_char"
_COL_END = "end_char"
_COL_TOKENS = "token_count"
_COL_META = "metadata_json"


@dataclass
class RetrievedChunk:
    text: str
    doc_id: str
    start_char: int
    end_char: int
    score: float
    dense_rank: Optional[int]
    sparse_rank: Optional[int]
    metadata: dict


_DOC_ID_RE = re.compile(r"^[\w .-]+$")


def _safe_doc_id(doc_id: str) -> str:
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
