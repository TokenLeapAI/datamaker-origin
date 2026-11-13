"""Appendix B: filter unwanted introductions from WRAP synthetic paraphrases."""

from __future__ import annotations

import re

# Phrases cited in Appendix B as unwanted synthetic preambles / artifacts.
UNWANTED_PHRASES = (
    "here's a paraphrase",
    "here is a paraphrase",
    "the following",
    "high-quality english",
    "high quality english",
)


def _contains_unwanted(text: str) -> bool:
    lower = text.lower()
    return any(phrase in lower for phrase in UNWANTED_PHRASES)


def _split_sentences(text: str) -> list[str]:
    """Lightweight sentence split stand-in for NLTK (Appendix B uses NLTK)."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p.strip()]


def remove_unwanted_part(text: str) -> str | None:
    """Filter extraneous introductions per Appendix B.

    Returns cleaned text, or None if the paraphrase should be discarded entirely
    because flagged keywords remain after attempted cleanup.
    """
    cleaned = text.strip()
    if not cleaned:
        return None

    sentences = _split_sentences(cleaned)
    if not sentences:
        return None

    first = sentences[0]
    # Appendix B: if the first sentence contains "\n\n" or ":", check the
    # segment before the delimiter for unwanted elements and drop it.
    for delimiter in ("\n\n", ":"):
        if delimiter in first:
            before, after = first.split(delimiter, 1)
            if _contains_unwanted(before):
                sentences[0] = after.strip()
                cleaned = " ".join(s for s in sentences if s.strip()).strip()
                break

    # Also handle multi-paragraph intros: drop a leading paragraph that is only preamble.
    if "\n\n" in cleaned:
        head, tail = cleaned.split("\n\n", 1)
        if _contains_unwanted(head) and not _contains_unwanted(tail):
            cleaned = tail.strip()

    if not cleaned:
        return None
    if _contains_unwanted(cleaned):
        return None
    return cleaned
