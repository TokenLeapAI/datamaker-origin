from __future__ import annotations

import json
import re
from typing import Any

_CLEAN_RE = re.compile(r"<CLEANED_TEXT>(.*?)</CLEANED_TEXT>", re.S)
_JSON_RE = re.compile(r"\{.*\}", re.S)


def parse_cleaned(text: str) -> str | None:
    raw = text or ""
    match = _CLEAN_RE.search(raw)
    if match:
        return match.group(1).strip("\n")
    stripped = raw.strip()
    if stripped:
        return stripped
    return ""


def extract_json_object(text: str) -> dict[str, Any] | None:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?", "", raw).strip()
        raw = re.sub(r"```$", "", raw).strip()
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        match = _JSON_RE.search(raw)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        return obj if isinstance(obj, dict) else None


def parse_kind(text: str) -> str | None:
    obj = extract_json_object(text)
    if not obj:
        return None
    flag = obj.get("is_article")
    if isinstance(flag, str):
        flag = flag.strip().lower() in {"true", "1", "yes"}
    if flag is True:
        return "paper"
    if flag is False:
        return "book"
    return None


def parse_fidelity(text: str) -> float | None:
    obj = extract_json_object(text) or {}
    for key in ("score", "mean", "fidelity"):
        if key in obj:
            try:
                return float(obj[key])
            except (TypeError, ValueError):
                pass
    match = re.search(r"(\d+(?:\.\d+)?)\s*/\s*10", text or "")
    if match:
        return float(match.group(1))
    return None
