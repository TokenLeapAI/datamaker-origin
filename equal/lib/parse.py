"""Parse EQUAL extract/refine JSON."""

from __future__ import annotations

from typing import Any

from lib.json_extract import extract_json_value


def parse_pairs(raw: str) -> list[dict[str, str]]:
    obj = extract_json_value(raw)
    if isinstance(obj, list):
        pairs_raw = obj
    elif isinstance(obj, dict):
        pairs_raw = obj.get("pairs")
        if pairs_raw is None and "question" in obj:
            pairs_raw = [obj]
    else:
        raise ValueError("extract/refine response must be object or list")
    if not isinstance(pairs_raw, list):
        raise ValueError("pairs must be a list")
    cleaned: list[dict[str, str]] = []
    for item in pairs_raw:
        if not isinstance(item, dict):
            continue
        q = item.get("question")
        a = item.get("answer")
        if not isinstance(q, str) or not q.strip():
            continue
        if not isinstance(a, str) or not a.strip():
            continue
        cleaned.append({"question": q.strip(), "answer": a.strip()})
    return cleaned
