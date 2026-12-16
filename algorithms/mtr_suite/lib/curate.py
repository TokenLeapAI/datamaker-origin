"""Corpus curation: wiki strip, recursive chunk, near-dedup, length filter.

Dedup backends: exact character 5-gram Jaccard, or MinHash-LSH (datasketch)
with optional exact Jaccard verification on LSH candidates.

Online NVIDIA / FineWeb-EDU stand-ins live in ``lib/quality.py`` and are applied
in ``run.py`` after this module's length/dedup pass.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

DEDUP_METHODS = ("jaccard", "minhash_lsh")
DedupMethod = Literal["jaccard", "minhash_lsh"]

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
    """Near-dedup via exact character 5-gram Jaccard (O(n²))."""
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


def _build_minhash(grams: set[str], *, num_perm: int):
    from datasketch import MinHash

    mh = MinHash(num_perm=num_perm)
    for gram in grams:
        mh.update(gram.encode("utf-8"))
    return mh


def dedup_chunks_minhash_lsh(
    chunks: list[Chunk],
    *,
    threshold: float,
    num_perm: int = 128,
    verify_jaccard: bool = True,
) -> list[Chunk]:
    """Near-dedup via MinHash-LSH; optionally verify hits with exact Jaccard."""
    from datasketch import MinHashLSH

    if num_perm < 16:
        raise ValueError("num_perm must be >= 16")
    # datasketch LSH requires threshold in (0, 1]
    lsh_threshold = min(max(threshold, 1e-6), 1.0)
    lsh = MinHashLSH(threshold=lsh_threshold, num_perm=num_perm)
    kept: list[Chunk] = []
    kept_grams: dict[str, set[str]] = {}
    for idx, chunk in enumerate(chunks):
        grams = _char_ngrams(chunk.text)
        if not grams:
            continue
        mh = _build_minhash(grams, num_perm=num_perm)
        key = f"c{idx}"
        candidates = lsh.query(mh)
        duplicate = False
        if candidates:
            if not verify_jaccard:
                duplicate = True
            else:
                for cand_key in candidates:
                    if jaccard(grams, kept_grams[cand_key]) >= threshold:
                        duplicate = True
                        break
        if duplicate:
            continue
        lsh.insert(key, mh)
        kept.append(chunk)
        kept_grams[key] = grams
    return kept


def dedup_chunks_by_method(
    chunks: list[Chunk],
    *,
    method: str,
    threshold: float,
    num_perm: int = 128,
) -> list[Chunk]:
    """Dispatch near-dedup to exact Jaccard or MinHash-LSH."""
    if method == "jaccard":
        return dedup_chunks(chunks, threshold=threshold)
    if method == "minhash_lsh":
        return dedup_chunks_minhash_lsh(
            chunks,
            threshold=threshold,
            num_perm=num_perm,
        )
    raise ValueError(f"Unknown dedup method '{method}'. Expected one of: {DEDUP_METHODS}")


def curate_corpus(
    docs: list[dict],
    *,
    chunk_size: int,
    min_chunk_chars: int,
    dedup_jaccard_threshold: float,
    dedup_method: str = "jaccard",
    minhash_num_perm: int = 128,
) -> list[Chunk]:
    """Full Stage-2 curation path (strip → chunk → length → near-dedup)."""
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
    return dedup_chunks_by_method(
        chunks,
        method=dedup_method,
        threshold=dedup_jaccard_threshold,
        num_perm=minhash_num_perm,
    )
