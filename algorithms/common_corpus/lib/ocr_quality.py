"""OCRoscope / OCRerrcr-style OCR quality stand-ins (heuristic; not pycld2 / HF)."""

from __future__ import annotations

import re
from typing import Any

_WORD_RE = re.compile(r"\S+")
_STOP_SHORT = {
    "a",
    "i",
    "an",
    "to",
    "of",
    "in",
    "on",
    "or",
    "is",
    "it",
    "as",
    "be",
    "by",
    "at",
    "we",
    "he",
    "me",
    "my",
    "do",
    "if",
    "so",
    "no",
    "yes",
    "up",
    "us",
    "am",
}


def _token_ocr_issue(core: str) -> tuple[float, str | None]:
    """Return ``(noise_weight, reason)`` for one stripped token core."""
    if not core:
        return 0.0, None
    # Digit intrusion: "4e", "10K" in prose OCR, "r e" shards with digits.
    if re.search(r"[A-Za-z]\d|\d[A-Za-z]", core):
        return 1.0, "digit_letter_mix"
    if re.search(r"(.)\1{4,}", core):
        return 1.0, "char_run"
    # Fused words without spaces: long alpha with internal lowercase→Upper
    # or unusually long all-lowercase blobs like "andunemployment"/"aloanprotect".
    if core.isalpha() and len(core) >= 12 and core.islower():
        return 0.8, "fused_lowercase"
    if core.isalpha() and re.search(r"[a-z][A-Z]", core):
        return 0.8, "camel_fuse"
    # Broken splits: single-letter alpha tokens that are not stopwords ("r", "e").
    if core.isalpha() and len(core) == 1 and core.lower() not in _STOP_SHORT:
        return 1.0, "shattered_unigram"
    if core.isalpha() and len(core) == 2 and core.lower() not in _STOP_SHORT:
        return 0.4, "shattered_bigram"
    return 0.0, None


def label_ocr_error_tokens(text: str) -> list[dict[str, Any]]:
    """OCRerrcr stand-in: per-token OCR-error labels (heuristic, not HF weights).

    Paper OCRerrcr marks token-level digitization errors. Here we reuse the same
    noise patterns as the document-level OCRoscope stand-in and emit
    ``{token, index, is_error, weight, reason}`` for each whitespace token.
    """
    labels: list[dict[str, Any]] = []
    for index, token in enumerate(_WORD_RE.findall(text)):
        core = token.strip(".,;:!?\"'()[]{}")
        weight, reason = _token_ocr_issue(core)
        labels.append(
            {
                "token": token,
                "index": index,
                "is_error": reason is not None,
                "weight": weight,
                "reason": reason,
            }
        )
    return labels


def estimate_ocr_quality(text: str) -> float:
    """Return a quality score in ``[0, 1]`` (1 = clean).

    Paper OCRoscope: fraction of rolling 7-grams whose language matches the
    document language (via cld2). Stand-in: penalize digit-letter mixes, fused
    words, and shattered short tokens typical of OCR.
    """
    tokens = _WORD_RE.findall(text)
    if not tokens:
        return 0.0
    if len(tokens) < 5:
        return 0.7

    noisy = 0.0
    for token in tokens:
        core = token.strip(".,;:!?\"'()[]{}")
        weight, _reason = _token_ocr_issue(core)
        noisy += weight

    rate = min(1.0, noisy / len(tokens))
    quality = max(0.0, 1.0 - rate)
    return round(quality, 4)


def needs_ocr_correction(text: str, *, threshold: float) -> tuple[float, bool]:
    quality = estimate_ocr_quality(text)
    return quality, quality < threshold
