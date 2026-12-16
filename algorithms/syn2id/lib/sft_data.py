"""Build Context2ID / Query2ID rows and interleave for Stage-1 SFT."""

from __future__ import annotations

from typing import Any


def make_context2id_row(
    *,
    chunk_id: str,
    doc_id: str,
    chunk_text: str,
    identifier: str,
) -> dict[str, Any]:
    return {
        "input": chunk_text,
        "output": identifier,
        "data_type": "context2id",
        "query_type": None,
        "doc_id": doc_id,
        "chunk_id": chunk_id,
    }


def make_query2id_row(
    *,
    chunk_id: str,
    doc_id: str,
    query: str,
    identifier: str,
    query_type: str,
) -> dict[str, Any]:
    return {
        "input": query,
        "output": identifier,
        "data_type": "query2id",
        "query_type": query_type,
        "doc_id": doc_id,
        "chunk_id": chunk_id,
    }


def interleave_sft(
    context_rows: list[dict[str, Any]],
    query_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Interleave Query2ID with Context2ID (paper Table 5).

    For each Query2ID row, emit the query then a Context2ID row (cycling the
    smaller Context2ID list). This upsamples Context2ID relative to simple
    concatenation when Query2ID is larger.
    """
    if not context_rows and not query_rows:
        return []
    if not context_rows:
        return list(query_rows)
    if not query_rows:
        return list(context_rows)

    out: list[dict[str, Any]] = []
    n_ctx = len(context_rows)
    for i, query_row in enumerate(query_rows):
        out.append(query_row)
        out.append(context_rows[i % n_ctx])
    return out
