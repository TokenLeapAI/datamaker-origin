"""Metadata formatting, 1:1 QA/doc mixing, replay, and optional packing."""

from __future__ import annotations

import math
import random


def format_qa_training_text(
    *,
    doc_name: str,
    company: str,
    author: str,
    question: str,
    response: str,
) -> str:
    meta_bits = [f'Document "{doc_name}"']
    if company:
        meta_bits.append(f"of {company}")
    if author:
        meta_bits.append(f"by {author}")
    header = " ".join(meta_bits) + "."
    return (
        f"{header}\n"
        f"Question: {question}\n"
        f"{response.strip()}"
    )


def format_focal_ar_training_text(
    *,
    strategy: str,
    doc_name: str,
    company: str,
    synthetic_document: str,
) -> str:
    # Appendix B Table 3 (FinanceBench-style metadata).
    company_bit = company if company else "unknown source"
    return (
        "Here's a learning strategy.\n"
        f"{strategy.strip()}\n"
        f'Apply this strategy to the document "{doc_name}" of {company_bit}.\n'
        f"Output: {synthetic_document.strip()}"
    )


def choose_one_to_one(
    qa_records: list[dict],
    doc_records: list[dict],
    *,
    rng: random.Random,
) -> tuple[list[dict], list[dict]]:
    """Sample equal counts for Synthetic Mixed Training 1:1 mix."""
    count = min(len(qa_records), len(doc_records))
    if count <= 0:
        return [], []
    qa_chosen = rng.sample(qa_records, count) if count < len(qa_records) else list(qa_records)
    doc_chosen = (
        rng.sample(doc_records, count) if count < len(doc_records) else list(doc_records)
    )
    return qa_chosen, doc_chosen


def replay_count_for_mix(*, synthetic_count: int, replay_ratio: float) -> int:
    """Return replay size so replay / (synthetic + replay) ~= replay_ratio."""
    if synthetic_count <= 0 or replay_ratio <= 0:
        return 0
    if replay_ratio >= 1:
        raise ValueError("replay_ratio must be < 1")
    return max(1, int(round(synthetic_count * replay_ratio / (1.0 - replay_ratio))))


def select_replay(
    replay_records: list[dict],
    *,
    count: int,
    rng: random.Random,
) -> list[dict]:
    if count <= 0:
        return []
    if not replay_records:
        return []
    if count >= len(replay_records):
        # Cycle if the fixture is tiny.
        repeats = int(math.ceil(count / len(replay_records)))
        pool = list(replay_records) * repeats
        return pool[:count]
    return rng.sample(replay_records, count)


def pack_with_eod(
    texts: list[str],
    *,
    sequence_length_chars: int,
    eod_delimiter: str,
) -> list[str]:
    """Character-level stand-in for paper token packing with EOD delimiter."""
    if sequence_length_chars <= 0:
        raise ValueError("sequence_length_chars must be positive")
    packed: list[str] = []
    current = ""
    for text in texts:
        piece = text.strip()
        if not piece:
            continue
        candidate = piece if not current else current + eod_delimiter + piece
        if len(candidate) <= sequence_length_chars:
            current = candidate
            continue
        if current:
            packed.append(current)
        if len(piece) <= sequence_length_chars:
            current = piece
        else:
            # Hard-split overlong single instances.
            start = 0
            while start < len(piece):
                chunk = piece[start : start + sequence_length_chars]
                packed.append(chunk)
                start += sequence_length_chars
            current = ""
    if current:
        packed.append(current)
    return packed
