"""BM25 passage retrieval (DataArc BM25Retriever)."""

from __future__ import annotations

from rank_bm25 import BM25Okapi

from lib.chunk import Chunk


def tokenize(text: str) -> list[str]:
    return text.lower().split()


def retrieve_passages(
    chunks: list[Chunk],
    keywords: list[str],
    *,
    top_k: int,
) -> list[Chunk]:
    if not chunks:
        return []
    if top_k <= 0:
        raise ValueError(f"top_k must be > 0, got {top_k}")

    documents = [chunk.text for chunk in chunks]
    tokenized_docs = [tokenize(doc) for doc in documents]
    query_tokens = tokenize(" ".join(keywords))
    bm25 = BM25Okapi(tokenized_docs)
    scores = bm25.get_scores(query_tokens)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    selected: list[Chunk] = []
    seen_text: set[str] = set()
    for idx in ranked:
        chunk = chunks[idx]
        if chunk.text in seen_text:
            continue
        seen_text.add(chunk.text)
        selected.append(chunk)
        if len(selected) >= top_k:
            break
    return selected
