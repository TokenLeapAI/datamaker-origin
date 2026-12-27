from __future__ import annotations

import json
import re
from typing import Any


def extract_json(raw: str) -> Any:
    text = (raw or "").strip()
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0].strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON found")


def as_dict(payload: Any) -> dict:
    return payload if isinstance(payload, dict) else {}


def extract_final_answer(text: str) -> str:
    match = re.search(r"Final Answer:\s*(Yes|No)\b", text or "", re.I)
    if match:
        return match.group(1).capitalize()
    match = re.search(r"\b(Yes|No)\b\s*$", (text or "").strip(), re.I)
    return match.group(1).capitalize() if match else ""


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (text or "").lower()))


def jaccard(a: str, b: str) -> float:
    left, right = tokenize(a), tokenize(b)
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)
