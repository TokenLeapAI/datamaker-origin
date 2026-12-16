"""Simple character / sentence chunking for KB-QA (DataFlow quick run)."""

from __future__ import annotations

import re

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_RE.split(cleaned) if p.strip()]
    return parts or [cleaned]


def char_chunks(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
    max_chunks: int,
) -> list[str]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be < chunk_size")
    if max_chunks < 1:
        raise ValueError("max_chunks must be >= 1")

    cleaned = text.strip()
    if not cleaned:
        return []

    # Prefer sentence-aware packing into ~chunk_size windows with overlap.
    sentences = split_sentences(cleaned)
    packed: list[str] = []
    buffer = ""
    for sentence in sentences:
        candidate = sentence if not buffer else f"{buffer} {sentence}"
        if len(candidate) <= chunk_size:
            buffer = candidate
            continue
        if buffer:
            packed.append(buffer)
            if len(packed) >= max_chunks:
                return packed
            # Overlap: keep a suffix of the previous buffer.
            if chunk_overlap > 0 and len(buffer) > chunk_overlap:
                overlap_text = buffer[-chunk_overlap:].lstrip()
            else:
                overlap_text = buffer if chunk_overlap > 0 else ""
            buffer = f"{overlap_text} {sentence}".strip() if overlap_text else sentence
            if len(buffer) > chunk_size:
                # Hard-slice oversized sentence.
                start = 0
                while start < len(buffer) and len(packed) < max_chunks:
                    end = start + chunk_size
                    packed.append(buffer[start:end])
                    if end >= len(buffer):
                        buffer = ""
                        break
                    start = max(0, end - chunk_overlap)
                buffer = ""
        else:
            start = 0
            while start < len(sentence) and len(packed) < max_chunks:
                end = start + chunk_size
                packed.append(sentence[start:end])
                if end >= len(sentence):
                    break
                start = max(0, end - chunk_overlap)
            buffer = ""
        if len(packed) >= max_chunks:
            return packed[:max_chunks]

    if buffer and len(packed) < max_chunks:
        packed.append(buffer)
    return packed[:max_chunks]


def build_chunk_records(
    doc_id: str,
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
    max_chunks: int,
) -> list[dict]:
    contents = char_chunks(
        text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        max_chunks=max_chunks,
    )
    records: list[dict] = []
    for index, content in enumerate(contents):
        records.append(
            {
                "id": f"{doc_id}__chunk_{index}",
                "doc_id": doc_id,
                "index": index,
                "content": content,
                "size": len(content),
            }
        )
    return records


def sliding_sentence_windows(
    text: str,
    *,
    window_size: int = 3,
) -> list[str]:
    sentences = split_sentences(text)
    if not sentences:
        return []
    if len(sentences) <= window_size:
        return [" ".join(sentences)]
    windows: list[str] = []
    for start in range(0, len(sentences) - window_size + 1):
        windows.append(" ".join(sentences[start : start + window_size]))
    return windows
