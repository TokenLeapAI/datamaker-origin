from __future__ import annotations

import json
import re
from typing import Any


def extract_json(raw: str) -> Any:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    for opener, closer in (("[", "]"), ("{", "}")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end != -1 and end > start:
            chunk = text[start : end + 1]
            try:
                return json.loads(chunk)
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON object or array found")


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def numbered_sentences(text: str) -> list[str]:
    return [f"[{i}]{sent}" for i, sent in enumerate(split_sentences(text), start=1)]


def parse_keypoints(raw: str, limit: int = 5) -> list[str]:
    points = []
    for line in raw.splitlines():
        match = re.match(r"^\s*\d+[\).:-]\s*(.+)$", line.strip())
        if match:
            points.append(match.group(1).strip())
    if not points:
        try:
            parsed = extract_json(raw)
            if isinstance(parsed, list):
                points = [str(item).strip() for item in parsed if str(item).strip()]
        except ValueError:
            pass
    return points[:limit]


def as_list(value: Any) -> list[dict]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        for key in ("questions", "qa_pairs", "items", "data"):
            if isinstance(value.get(key), list):
                return [item for item in value[key] if isinstance(item, dict)]
        return [value]
    return []


def field(item: dict, *names: str, default: str = "") -> str:
    for name in names:
        if name in item and item[name] not in (None, ""):
            return str(item[name])
    return default
