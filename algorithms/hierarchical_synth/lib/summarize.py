"""Hierarchical summarization helpers."""

from __future__ import annotations

from lib.chunk import HierarchicalDocument, MediumChunk, SmallChunk, hierarchical_split
from lib.io_utils import fill_prompt_template


def build_hierarchy(
    *,
    doc_id: str,
    text: str,
    small_chunk_tokens: int,
    medium_chunk_tokens: int,
    title: str = "",
) -> HierarchicalDocument:
    mediums = hierarchical_split(
        text,
        small_chunk_tokens=small_chunk_tokens,
        medium_chunk_tokens=medium_chunk_tokens,
    )
    return HierarchicalDocument(
        doc_id=doc_id,
        text=text,
        medium_chunks=mediums,
        title=title,
    )


def make_summary_prompt(template: str, *, chunk: str, word_limit: int) -> str:
    return fill_prompt_template(
        template,
        chunk=chunk,
        word_limit=str(word_limit),
    )


def apply_small_summary(doc: HierarchicalDocument, medium_idx: int, small_idx: int, summary: str) -> None:
    doc.medium_chunks[medium_idx].small_chunks[small_idx] = SmallChunk(
        index=small_idx,
        text=doc.medium_chunks[medium_idx].small_chunks[small_idx].text,
        summary=summary.strip(),
    )


def apply_medium_summary(doc: HierarchicalDocument, medium_idx: int, summary: str) -> None:
    medium = doc.medium_chunks[medium_idx]
    doc.medium_chunks[medium_idx] = MediumChunk(
        index=medium.index,
        text=medium.text,
        small_chunks=medium.small_chunks,
        summary=summary.strip(),
    )


def preview_text(text: str, *, max_len: int = 60) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3] + "..."
