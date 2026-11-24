"""Recursive character chunker (DataArc RecursiveChunker)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    index: int
    text: str


class RecursiveChunker:
    """Hierarchical split with separators [\"\\n\\n\", \"\\n\", \". \", \" \"]."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separators: list[str] | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
        if chunk_overlap < 0:
            raise ValueError(f"chunk_overlap must be >= 0, got {chunk_overlap}")
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be < chunk_size ({chunk_size})"
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " "]

    def chunk_text(self, text: str) -> list[str]:
        if not text:
            return []
        return self._split_recursive(text, self.separators)

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]
        if not separators:
            return self._force_split(text)

        sep = separators[0]
        parts = text.split(sep)
        if len(parts) == 1:
            return self._split_recursive(text, separators[1:])

        chunks: list[str] = []
        current = ""
        for part in parts:
            if not part:
                continue
            test = current + sep + part if current else part
            if len(test) <= self.chunk_size:
                current = test
            else:
                if current:
                    chunks.append(current)
                if len(part) > self.chunk_size:
                    chunks.extend(self._split_recursive(part, separators[1:]))
                    current = ""
                else:
                    current = part
        if current:
            chunks.append(current)
        return chunks

    def _force_split(self, text: str) -> list[str]:
        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunks.append(text[start:end])
            start = end - self.chunk_overlap
            if start >= len(text):
                break
        return chunks


def chunk_documents(
    documents: list[dict],
    *,
    chunk_size: int,
    chunk_overlap: int,
    max_chunks: int | None = None,
) -> list[Chunk]:
    chunker = RecursiveChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: list[Chunk] = []
    for doc in documents:
        doc_id = doc["id"]
        texts = chunker.chunk_text(doc["text"])
        for index, text in enumerate(texts):
            content = text.strip()
            if not content:
                continue
            chunks.append(
                Chunk(
                    id=f"{doc_id}-c{index}",
                    doc_id=doc_id,
                    index=index,
                    text=content,
                )
            )
            if max_chunks is not None and len(chunks) >= max_chunks:
                return chunks
    return chunks
