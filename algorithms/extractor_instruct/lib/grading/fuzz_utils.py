"""Lightweight fuzzy string ratios (difflib stand-in for fuzzywuzzy/rapidfuzz)."""

from __future__ import annotations

import difflib
import re


def _ratio(a: str, b: str) -> float:
    if not a and not b:
        return 100.0
    return difflib.SequenceMatcher(None, a, b).ratio() * 100.0


def ratio(a: str, b: str) -> float:
    return _ratio(a, b)


def partial_ratio(a: str, b: str) -> float:
    if not a or not b:
        return _ratio(a, b)
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    if shorter in longer:
        return 100.0
    best = 0.0
    window = len(shorter)
    for i in range(0, len(longer) - window + 1):
        best = max(best, _ratio(shorter, longer[i : i + window]))
    return best


def token_sort_ratio(a: str, b: str) -> float:
    sa = " ".join(sorted(re.findall(r"\S+", a)))
    sb = " ".join(sorted(re.findall(r"\S+", b)))
    return _ratio(sa, sb)


def token_set_ratio(a: str, b: str) -> float:
    ta = set(re.findall(r"\S+", a))
    tb = set(re.findall(r"\S+", b))
    if not ta and not tb:
        return 100.0
    intersection = " ".join(sorted(ta & tb))
    diff_a = " ".join(sorted(ta - tb))
    diff_b = " ".join(sorted(tb - ta))
    combined_a = (intersection + " " + diff_a).strip()
    combined_b = (intersection + " " + diff_b).strip()
    return max(
        _ratio(intersection, combined_a),
        _ratio(intersection, combined_b),
        _ratio(combined_a, combined_b),
    )


class fuzz:
    ratio = staticmethod(ratio)
    partial_ratio = staticmethod(partial_ratio)
    token_sort_ratio = staticmethod(token_sort_ratio)
    token_set_ratio = staticmethod(token_set_ratio)
