"""GSM8K-style answer extraction and equality (no veRL dependency)."""

from __future__ import annotations

import re


_NUMBER_RE = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")
_IGNORE_PATTERNS = (
    re.compile(r","),
    re.compile(r"\$"),
    re.compile(r"(?s).*####\s*"),
    re.compile(r"\.$"),
)


def extract_answer(text: str | None) -> str | None:
    """Extract a numeric answer, preferring a ``####`` suffix (paper / GSM8K)."""
    if text is None:
        return None
    raw = str(text).strip()
    if not raw:
        return None

    candidate = raw
    for marker in ("####", "###", "##"):
        if marker in candidate:
            candidate = candidate[candidate.find(marker) :]
            break

    matches = _NUMBER_RE.findall(candidate)
    if not matches:
        return None

    last = matches[-1]
    if isinstance(last, tuple):
        piece = next((m for m in last if m), "")
    else:
        piece = str(last)
    text_out = piece.strip()
    for pattern in _IGNORE_PATTERNS:
        text_out = pattern.sub("", text_out)

    if text_out.count(".") > 1:
        first = text_out.find(".")
        second = text_out.find(".", first + 1)
        text_out = text_out[:second]

    try:
        return str(float(text_out))
    except ValueError:
        return None


def answers_equal(pred: str | None, label: str | None, *, tol: float = 1e-3) -> bool:
    pred_v = extract_answer(pred)
    label_v = extract_answer(label)
    if pred_v is None or label_v is None:
        return False
    try:
        return abs(float(pred_v) - float(label_v)) <= tol
    except ValueError:
        return pred_v == label_v


def is_parseable_output(text: str | None) -> bool:
    return extract_answer(text) is not None
