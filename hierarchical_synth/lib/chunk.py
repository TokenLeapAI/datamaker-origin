"""Hierarchical document splitting (whitespace-token stand-in for paper 4K/12K)."""

from __future__ import annotations

from dataclasses import dataclass


def whitespace_tokens(text: str) -> list[str]:
    return text.split()


def whitespace_token_count(text: str) -> int:
    return len(whitespace_tokens(text))


def join_tokens(tokens: list[str]) -> str:
    return " ".join(tokens)


@dataclass(frozen=True)
class SmallChunk:
    index: int
    text: str
    summary: str = ""


@dataclass
class MediumChunk:
    index: int
    text: str
    small_chunks: list[SmallChunk]
    summary: str = ""


@dataclass
class HierarchicalDocument:
    doc_id: str
    text: str
    medium_chunks: list[MediumChunk]
    full_summary: str = ""
    title: str = ""


def hierarchical_split(
    text: str,
    *,
    small_chunk_tokens: int,
    medium_chunk_tokens: int,
) -> list[MediumChunk]:
    if small_chunk_tokens < 1:
        raise ValueError("small_chunk_tokens must be >= 1")
    if medium_chunk_tokens < small_chunk_tokens:
        raise ValueError("medium_chunk_tokens must be >= small_chunk_tokens")

    tokens = whitespace_tokens(text)
    if not tokens:
        raise ValueError("Cannot split empty text")

    mediums: list[MediumChunk] = []
    medium_index = 0
    for medium_start in range(0, len(tokens), medium_chunk_tokens):
        medium_toks = tokens[medium_start : medium_start + medium_chunk_tokens]
        smalls: list[SmallChunk] = []
        small_index = 0
        for small_start in range(0, len(medium_toks), small_chunk_tokens):
            small_toks = medium_toks[small_start : small_start + small_chunk_tokens]
            smalls.append(
                SmallChunk(
                    index=small_index,
                    text=join_tokens(small_toks),
                )
            )
            small_index += 1
        mediums.append(
            MediumChunk(
                index=medium_index,
                text=join_tokens(medium_toks),
                small_chunks=smalls,
            )
        )
        medium_index += 1
    return mediums
