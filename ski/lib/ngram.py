"""Sentence split and n-gram knowledge windows (upstream-style non-overlapping)."""

from __future__ import annotations

import re

_ABBREV = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|e\.g|i\.e|Fig|Eq|No)\.$",
    re.IGNORECASE,
)
_SENT_END = re.compile(r"([.!?]+)(?:\s+|$)")


def split_sentences(text: str) -> list[str]:
    """Lightweight sentence tokenizer (stand-in for NLTK punkt)."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return []

    sentences: list[str] = []
    start = 0
    for match in _SENT_END.finditer(cleaned):
        end = match.end()
        candidate = cleaned[start:end].strip()
        if not candidate:
            start = end
            continue
        # Keep common abbreviations attached to the following text.
        prefix = cleaned[start : match.end(1)].rstrip()
        if _ABBREV.search(prefix) and end < len(cleaned):
            continue
        sentences.append(candidate)
        start = end
    tail = cleaned[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def get_ngram_windows(paragraph: str, n_gram: int) -> list[str]:
    """Non-overlapping n-sentence windows (matches upstream ``get_ngram_sentences``)."""
    if n_gram < 1:
        raise ValueError(f"n_gram must be >= 1, got {n_gram}")
    sentences = split_sentences(paragraph)
    if not sentences:
        return []
    windows: list[str] = []
    for i in range(0, len(sentences), n_gram):
        chunk = sentences[i : i + n_gram]
        windows.append(" ".join(chunk))
    return windows
