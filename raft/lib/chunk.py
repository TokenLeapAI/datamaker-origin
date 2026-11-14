"""Whitespace-token chunking stand-in for RAFT SemanticChunker."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    text: str
    source_doc_id: str


def whitespace_tokens(text: str) -> list[str]:
    return text.split()


def chunk_documents(
    documents: list[dict],
    *,
    chunk_size: int,
) -> list[Chunk]:
    """Split each document into contiguous whitespace-token windows of ``chunk_size``.

    Stand-in for gorilla ``raft.py`` SemanticChunker + Ada embeddings. Windows do not
    overlap. Documents shorter than ``chunk_size`` yield a single chunk.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")

    chunks: list[Chunk] = []
    for doc in documents:
        doc_id = str(doc["id"])
        tokens = whitespace_tokens(str(doc["text"]))
        if not tokens:
            continue
        for start in range(0, len(tokens), chunk_size):
            window = tokens[start : start + chunk_size]
            text = " ".join(window).strip()
            if not text:
                continue
            chunks.append(
                Chunk(
                    chunk_id=len(chunks),
                    text=text,
                    source_doc_id=doc_id,
                )
            )
    return chunks
