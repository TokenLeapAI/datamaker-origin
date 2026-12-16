"""Heuristic cleaning from Appendix B.

Boilerplate examples in the paper: ``Notes: ...``, ``Please note that ...``,
``The above is as required ...``, ``The following is...``. Keyword-coverage
formula and the 160-character short-line cutoff are stand-ins.

``cap_source`` and ``find_high_frequency_lines`` are stand-ins for the paper's
4096-token prompt cap and for boilerplate mined over the full synthetic corpus.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

_PREFIX = re.compile(
    r"^(notes\s*:|please note that|the above is as required|the following is)\b",
    re.IGNORECASE,
)
_TOKEN = re.compile(r"[a-z0-9]+")
SHORT_BOILERPLATE_LINE_CHARS = 160

_STOPWORDS = frozenset(
    {
        "that",
        "this",
        "with",
        "from",
        "have",
        "were",
        "been",
        "they",
        "their",
        "there",
        "which",
        "about",
        "would",
        "could",
        "should",
        "these",
        "those",
        "into",
        "than",
        "then",
        "them",
        "your",
        "what",
        "when",
        "where",
        "while",
        "because",
        "through",
        "also",
        "such",
        "some",
        "more",
        "most",
        "other",
        "only",
        "over",
        "after",
        "before",
        "under",
        "between",
        "each",
        "many",
        "much",
        "very",
        "just",
        "like",
        "make",
        "made",
        "using",
        "used",
        "does",
        "doing",
        "will",
        "shall",
        "being",
        "both",
        "same",
        "including",
        "within",
        "without",
        "across",
        "during",
        "first",
        "second",
        "third",
        "based",
        "example",
        "examples",
        "text",
        "original",
    }
)


@dataclass(frozen=True)
class CleanResult:
    text: str
    keyword_coverage: float
    boilerplate_lines_removed: int
    reason: str | None

    @property
    def kept(self) -> bool:
        return self.reason is None


def cap_source(text: str, max_chars: int) -> tuple[str, bool]:
    """Truncate ``text`` to ``max_chars``, breaking on a space when possible.

    Returns the text to send to the model and whether truncation happened.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    if len(text) <= max_chars:
        return text, False
    clipped = text[:max_chars]
    split_at = clipped.rfind(" ")
    if split_at >= max_chars // 2:
        clipped = clipped[:split_at]
    return clipped.rstrip(), True


def line_key(line: str) -> str:
    return " ".join(line.split()).casefold()


def find_high_frequency_lines(
    texts: list[str],
    *,
    min_docs: int,
    min_fraction: float,
    min_chars: int,
) -> set[str]:
    """Normalized lines that repeat across enough kept documents.

    A line counts once per document. It is high-frequency when it appears in
    at least ``min_docs`` documents and in at least ``min_fraction`` of them,
    and its normalized form is at least ``min_chars`` long.
    """
    if min_docs < 1:
        raise ValueError("min_docs must be >= 1")
    if len(texts) < min_docs:
        return set()
    presence: dict[str, int] = {}
    for text in texts:
        keys: set[str] = set()
        for line in text.splitlines():
            key = line_key(line)
            if len(key) >= min_chars:
                keys.add(key)
        for key in keys:
            presence[key] = presence.get(key, 0) + 1
    needed = max(min_docs, math.ceil(min_fraction * len(texts)))
    return {key for key, count in presence.items() if count >= needed}


def strip_normalized_lines(text: str, keys: set[str]) -> tuple[str, int]:
    """Drop lines whose normalized form is in ``keys``. Returns text and count."""
    if not keys:
        return text, 0
    kept: list[str] = []
    removed = 0
    for line in text.splitlines():
        if line_key(line) in keys:
            removed += 1
            continue
        kept.append(line.rstrip())
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    return cleaned, removed


def content_tokens(text: str) -> set[str]:
    return {
        token
        for token in _TOKEN.findall(text.lower())
        if len(token) >= 4 and token not in _STOPWORDS
    }


def keyword_coverage(source: str, rewritten: str) -> float:
    """Fraction of source content tokens that also appear in ``rewritten``."""
    source_tokens = content_tokens(source)
    if not source_tokens:
        return 1.0
    rewritten_tokens = content_tokens(rewritten)
    overlap = source_tokens & rewritten_tokens
    return len(overlap) / len(source_tokens)


def strip_boilerplate(text: str) -> tuple[str, int]:
    """Drop short boilerplate lines and strip the prefix from long ones.

    Returns cleaned text and the number of lines that matched a prefix.
    """
    kept: list[str] = []
    removed = 0
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            kept.append("")
            continue
        if not _PREFIX.match(stripped):
            kept.append(line.rstrip())
            continue
        removed += 1
        if len(stripped) <= SHORT_BOILERPLATE_LINE_CHARS:
            continue
        remainder = _PREFIX.sub("", stripped, count=1).strip(" \t:-")
        if remainder:
            kept.append(remainder)
    cleaned = "\n".join(kept).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned, removed


def clean_reformulation(
    source: str,
    rewritten: str,
    *,
    min_cleaned_chars: int,
    min_keyword_coverage: float,
) -> CleanResult:
    cleaned, removed = strip_boilerplate(rewritten)
    coverage = keyword_coverage(source, cleaned)
    if len(cleaned) < min_cleaned_chars:
        return CleanResult(
            text=cleaned,
            keyword_coverage=coverage,
            boilerplate_lines_removed=removed,
            reason="too_short_after_boilerplate",
        )
    if coverage < min_keyword_coverage:
        return CleanResult(
            text=cleaned,
            keyword_coverage=coverage,
            boilerplate_lines_removed=removed,
            reason="low_keyword_coverage",
        )
    return CleanResult(
        text=cleaned,
        keyword_coverage=coverage,
        boilerplate_lines_removed=removed,
        reason=None,
    )
