"""Corpus curation: wiki strip, recursive chunk, Jaccard dedup, length filter."""

from __future__ import annotations

import re
from dataclasses import dataclass

WIKI_TAIL_MARKERS = (
    "\n\nSee also",
    "\n\nReferences",
    "\n\nExternal links",
    "\n\nNotes and references",
    "\n\nNotes",
    "\n\nFurther reading",
)

CHUNK_SEPARATORS = (
    "\n\n",
    "\n",
    ". ",
    "! ",
    "? ",
    ", ",
    " ",
    "",
)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source_id: str
    text: str


def strip_wiki_boilerplate(text: str) -> str:
    """Drop Wikipedia-style trailing sections (paper `data_process/filter.py`)."""
    cleaned = text
    for marker in WIKI_TAIL_MARKERS:
        idx = cleaned.find(marker)
        if idx != -1:
            cleaned = cleaned[:idx]
    return cleaned.strip()


def _split_once(text: str, separator: str) -> list[str]:
    if separator == "":
        return list(text)
    if not separator:
        return [text]
    parts = text.split(separator)
    if len(parts) == 1:
        return parts
    # Keep separator attached to preceding piece except for empty sep.
    rebuilt: list[str] = []
    for i, part in enumerate(parts):
        if i < len(parts) - 1:
            rebuilt.append(part + separator)
        else:
            if part:
                rebuilt.append(part)
    return rebuilt


def _merge_splits(splits: list[str], *, chunk_size: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for piece in splits:
        if not piece:
            continue
        if len(piece) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_recursive_split(piece, separators=CHUNK_SEPARATORS[1:], chunk_size=chunk_size))
            continue
        candidate = current + piece if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = piece
    if current:
        chunks.append(current)
    return chunks


def _recursive_split(text: str, *, separators: tuple[str, ...], chunk_size: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if text else []
    if not separators:
        # Hard cut as last resort.
        return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
    sep, *rest = separators
    pieces = _split_once(text, sep)
    if len(pieces) == 1 and rest:
        return _recursive_split(text, separators=tuple(rest), chunk_size=chunk_size)
    return _merge_splits(pieces, chunk_size=chunk_size)


def recursive_chunk_text(text: str, *, chunk_size: int) -> list[str]:
    """Stdlib stand-in for langchain RecursiveCharacterTextSplitter."""
    raw_chunks = _recursive_split(text, separators=CHUNK_SEPARATORS, chunk_size=chunk_size)
    cleaned: list[str] = []
    for chunk in raw_chunks:
        piece = chunk.strip()
        if piece.endswith("\n\n"):
            piece = piece[:-2].rstrip()
        else:
            last_double = piece.rfind("\n\n")
            if last_double != -1:
                tail = piece[last_double + 2 :]
                if len(tail.split()) <= 5:
                    piece = piece[:last_double].rstrip()
        if piece:
            cleaned.append(piece)
    return cleaned


def _char_ngrams(text: str, n: int = 5) -> set[str]:
    normalized = re.sub(r"\s+", " ", text.lower()).strip()
    if len(normalized) < n:
        return {normalized} if normalized else set()
    return {normalized[i : i + n] for i in range(len(normalized) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def dedup_chunks(
    chunks: list[Chunk],
    *,
    threshold: float,
) -> list[Chunk]:
    """Near-dedup via character 5-gram Jaccard (MinHash-LSH stand-in)."""
    kept: list[Chunk] = []
    kept_grams: list[set[str]] = []
    for chunk in chunks:
        grams = _char_ngrams(chunk.text)
        duplicate = False
        for prior in kept_grams:
            if jaccard(grams, prior) >= threshold:
                duplicate = True
                break
        if duplicate:
            continue
        kept.append(chunk)
        kept_grams.append(grams)
    return kept


def curate_corpus(
    docs: list[dict],
    *,
    chunk_size: int,
    min_chunk_chars: int,
    dedup_jaccard_threshold: float,
) -> list[Chunk]:
    """Full Stage-0 curation path for a tiny fixture corpus."""
    chunks: list[Chunk] = []
    for doc in docs:
        source_id = doc["id"]
        text = strip_wiki_boilerplate(doc["text"])
        if not text:
            continue
        pieces = recursive_chunk_text(text, chunk_size=chunk_size)
        for i, piece in enumerate(pieces):
            if len(piece) < min_chunk_chars:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{source_id}::c{i}",
                    source_id=source_id,
                    text=piece,
                )
            )
    return dedup_chunks(chunks, threshold=dedup_jaccard_threshold)
