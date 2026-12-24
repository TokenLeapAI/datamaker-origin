from __future__ import annotations

import json
import re
from typing import Any


def extract_json_object(text: str) -> dict[str, Any]:
    if not text:
        raise ValueError("empty LLM response")
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped).strip()
        stripped = re.sub(r"```$", "", stripped).strip()
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    last = None
    depth = 0
    start = -1
    for i, ch in enumerate(stripped):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start != -1:
                last = stripped[start : i + 1]
    if last is None:
        raise ValueError("no JSON object in LLM response")
    obj = json.loads(last)
    if not isinstance(obj, dict):
        raise ValueError("JSON root is not an object")
    return obj


def parse_relation(text: str) -> dict[str, Any]:
    obj = extract_json_object(text)
    rel = str(obj.get("predicted_relationship") or "").strip()
    triple = obj.get("KG_triple")
    if not isinstance(triple, list) or len(triple) != 3:
        raise ValueError("KG_triple must be a 3-element list")
    try:
        confidence = int(round(float(obj.get("confidence", 0))))
    except (TypeError, ValueError) as exc:
        raise ValueError("confidence is not numeric") from exc
    confidence = max(0, min(100, confidence))
    reasoning = str(obj.get("reasoning") or "").strip()
    return {
        "predicted_relationship": rel,
        "KG_triple": [str(triple[0]), str(triple[1]), str(triple[2])],
        "confidence": confidence,
        "reasoning": reasoning,
    }


def parse_description(text: str) -> str:
    try:
        obj = extract_json_object(text)
        desc = str(obj.get("description") or "").strip()
        if desc:
            return desc
    except (ValueError, json.JSONDecodeError):
        pass
    stripped = (text or "").strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped).strip()
        stripped = re.sub(r"```$", "", stripped).strip()
    if len(stripped) >= 40 and "{" not in stripped[:20]:
        return stripped
    raise ValueError("empty description")
