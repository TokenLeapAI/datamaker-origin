"""Parse the Limited Consistency judger JSON (Appendix E.2 Prompt 4)."""

from __future__ import annotations

import re
from typing import Any

from lib.json_extract import extract_json_value

_SCORE = re.compile(r"^\s*([1-5])(?:\s*/\s*5|\s*points?)?\s*$", re.IGNORECASE)


def parse_score(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and 1 <= value <= 5:
        return value
    if isinstance(value, float) and value.is_integer() and 1 <= int(value) <= 5:
        return int(value)
    if isinstance(value, str):
        match = _SCORE.fullmatch(value)
        if match:
            return int(match.group(1))
    return None


def parse_judgment(raw: str) -> tuple[int, str] | None:
    """Return ``(score, analysis)`` or None if the response is not a 1–5 judgment."""
    try:
        data = extract_json_value(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    node = data.get("A", data.get("a"))
    if not isinstance(node, dict):
        node = data
    score = parse_score(node.get("score", node.get("Score")))
    if score is None:
        return None
    analysis = node.get("analysis", node.get("Analysis", ""))
    if not isinstance(analysis, str):
        analysis = str(analysis)
    return score, analysis.strip()
