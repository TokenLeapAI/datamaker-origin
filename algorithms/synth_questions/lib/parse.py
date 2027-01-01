from __future__ import annotations

import json
import re
from typing import Any


def extract_json(raw: str) -> Any:
    text = raw.strip()
    match = re.search(r"```json(.*?)```", text, re.S)
    if match:
        text = match.group(1).strip()
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON found")


def tokens(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if len(tok) > 2}


def jaccard(a: str, b: str) -> float:
    left, right = tokens(a), tokens(b)
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def total_score(scores: dict) -> int:
    total = 0
    for value in scores.values():
        if isinstance(value, dict) and int(value.get("score", 0)) >= 1:
            total += 1
    return total
