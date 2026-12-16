"""Hybrid chunking for Easy Dataset (paper Sec. 3 Text Chunking)."""

from __future__ import annotations


def _coarse_split(text: str) -> list[str]:
    """Initial coarse-grained segmentation on blank lines, then single newlines."""
    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(parts) <= 1:
        parts = [p.strip() for p in text.split("\n") if p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _split_by_delimiter(text: str, delimiter: str) -> list[str]:
    if delimiter not in text:
        return [text]
    pieces = [p.strip() for p in text.split(delimiter) if p.strip()]
    if len(pieces) <= 1:
        return [text]
    # Re-attach delimiter to non-final pieces when it is sentence-like.
    if delimiter.strip() in {".", "!", "?", "。", "！", "？"} or delimiter.endswith(
        (". ", "! ", "? ", "。", "！", "？")
    ):
        rebuilt: list[str] = []
        for index, piece in enumerate(pieces):
            if index < len(pieces) - 1 and not piece.endswith(
                (".", "!", "?", "。", "！", "？")
            ):
                rebuilt.append(piece + delimiter.rstrip())
            else:
                rebuilt.append(piece)
        return rebuilt
    return pieces


def _hard_slice(text: str, max_length: int) -> list[str]:
    return [text[i : i + max_length] for i in range(0, len(text), max_length)]


def _recursive_split(text: str, max_length: int, delimiters: tuple[str, ...]) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_length:
        return [text]
    if not delimiters:
        return _hard_slice(text, max_length)

    delimiter, *rest = delimiters
    pieces = _split_by_delimiter(text, delimiter)
    if len(pieces) == 1:
        return _recursive_split(text, max_length, tuple(rest))

    result: list[str] = []
    for piece in pieces:
        if len(piece) <= max_length:
            result.append(piece)
        else:
            result.extend(_recursive_split(piece, max_length, tuple(rest)))
    return result


def _merge_short(chunks: list[str], min_length: int, max_length: int) -> list[str]:
    """Merge neighboring short segments to meet min_length when possible.

    Orphan shorts that cannot fit under max_length are still attached to the
    next (or previous) neighbor so tiny heading-only chunks are not left alone.
    """
    if not chunks:
        return []
    merged: list[str] = []
    buffer = chunks[0]
    for chunk in chunks[1:]:
        if len(buffer) < min_length:
            candidate = f"{buffer}\n\n{chunk}"
            if len(candidate) <= max_length:
                buffer = candidate
                continue
            # Prefer absorbing the short buffer into the previous chunk.
            if merged:
                back = f"{merged[-1]}\n\n{buffer}"
                if len(back) <= max_length:
                    merged[-1] = back
                    buffer = chunk
                    continue
            # Last resort: attach short head to the next chunk even if over max.
            buffer = candidate
            continue
        merged.append(buffer)
        buffer = chunk

    if merged and len(buffer) < min_length:
        back = f"{merged[-1]}\n\n{buffer}"
        if len(back) <= max_length:
            merged[-1] = back
        else:
            # Absorb trailing short remnant into previous chunk.
            merged[-1] = back
    else:
        merged.append(buffer)
    return merged


def hybrid_chunk(
    text: str,
    *,
    min_length: int,
    max_length: int,
    delimiters: tuple[str, ...],
    max_chunks: int | None = None,
) -> list[str]:
    """
    Structure-aware hybrid chunking:

    1. Coarse split on line breaks
    2. Recursively split long pieces with user delimiters
    3. Merge neighboring short pieces under length constraints
    """
    if min_length < 1 or max_length < 1:
        raise ValueError("min_length and max_length must be >= 1")
    if min_length > max_length:
        raise ValueError("min_length must be <= max_length")

    cleaned = text.strip()
    if not cleaned:
        return []

    coarse = _coarse_split(cleaned)
    split_parts: list[str] = []
    for part in coarse:
        split_parts.extend(_recursive_split(part, max_length, delimiters))

    merged = _merge_short(split_parts, min_length=min_length, max_length=max_length)
    if max_chunks is not None and max_chunks > 0:
        merged = merged[:max_chunks]
    return merged


def build_chunk_records(
    doc_id: str,
    text: str,
    *,
    min_length: int,
    max_length: int,
    delimiters: tuple[str, ...],
    max_chunks: int,
) -> list[dict]:
    contents = hybrid_chunk(
        text,
        min_length=min_length,
        max_length=max_length,
        delimiters=delimiters,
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
