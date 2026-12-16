"""Extract a JSON object or array from a model response."""

from __future__ import annotations

import json
import re
from typing import Any


def strip_markdown_fence(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def extract_json_value(raw: str) -> Any:
    """Return the first JSON object or array found in ``raw``.

    Raises ValueError when nothing parses. Curly quotes are normalized, and a
    single trailing-comma cleanup is attempted.
    """
    text = strip_markdown_fence(raw)
    text = (
        text.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )
    obj_at = text.find("{")
    arr_at = text.find("[")
    if obj_at < 0 and arr_at < 0:
        raise ValueError("no JSON object or array in model response")
    if arr_at >= 0 and (obj_at < 0 or arr_at < obj_at):
        start = arr_at
        end = text.rfind("]")
    else:
        start = obj_at
        end = text.rfind("}")
    if end <= start:
        raise ValueError("truncated JSON in model response")
    blob = text[start : end + 1]
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        fixed = re.sub(r",\s*([}\]])", r"\1", blob)
        return json.loads(fixed)
