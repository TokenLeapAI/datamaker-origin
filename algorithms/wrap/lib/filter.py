"""Appendix B: filter unwanted introductions from WRAP synthetic paraphrases."""

from __future__ import annotations

import nltk
from nltk.tokenize import sent_tokenize

# Phrases cited in Appendix B as unwanted synthetic preambles / artifacts.
UNWANTED_PHRASES = (
    "here's a paraphrase",
    "here is a paraphrase",
    "the following",
    "high-quality english",
    "high quality english",
)

_PUNKT_READY = False


def _ensure_punkt() -> None:
    """Download NLTK punkt models once if missing (Appendix B sentence split)."""
    global _PUNKT_READY
    if _PUNKT_READY:
        return
    for name in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{name}")
        except LookupError:
            ok = nltk.download(name, quiet=True)
            if not ok:
                raise RuntimeError(
                    f"NLTK '{name}' data missing. Run: python -m nltk.downloader {name}"
                ) from None
    _PUNKT_READY = True


def _contains_unwanted(text: str) -> bool:
    lower = text.lower()
    return any(phrase in lower for phrase in UNWANTED_PHRASES)


def _split_sentences(text: str) -> list[str]:
    """NLTK sentence split as in Appendix B."""
    _ensure_punkt()
    stripped = text.strip()
    if not stripped:
        return []
    return [s for s in sent_tokenize(stripped) if s.strip()]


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
