"""Whitespace-token chunking and sentence splitting stand-ins."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    index: int


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def whitespace_tokens(text: str) -> list[str]:
    return [tok for tok in text.split() if tok]


def chunk_documents(docs: list[dict], *, chunk_size: int) -> list[Chunk]:
    """Split each document into non-overlapping whitespace-token windows."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    chunks: list[Chunk] = []
    for doc in docs:
        doc_id = doc["id"]
        tokens = whitespace_tokens(doc["text"])
        if not tokens:
            continue
        index = 0
        for start in range(0, len(tokens), chunk_size):
            window = tokens[start : start + chunk_size]
            text = " ".join(window).strip()
            if not text:
                continue
            chunk_id = f"{doc_id}::c{index}"
            chunks.append(
                Chunk(chunk_id=chunk_id, doc_id=doc_id, text=text, index=index)
            )
            index += 1
    return chunks


def split_sentences(text: str, *, max_sentences: int) -> list[str]:
    """Simple sentence split; keep up to max_sentences non-empty parts."""
    parts = [p.strip() for p in _SENTENCE_SPLIT.split(text.strip()) if p.strip()]
    if not parts:
        return []
    return parts[:max_sentences]
