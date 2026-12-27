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
    for opener, closer in (("[", "]"), ("{", "}")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start >= 0 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON found")


def as_list(payload: Any) -> list:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("triples", "items", "qa", "pairs"):
            if isinstance(payload.get(key), list):
                return payload[key]
        return [payload]
    return []


def only_triples(triples: list) -> list[dict]:
    out = []
    for item in triples or []:
        if not isinstance(item, dict):
            continue
        h = str(item.get("h") or item.get("subject") or "").strip()
        r = str(item.get("r") or item.get("predicate") or "").strip()
        t = str(item.get("t") or item.get("object") or "").strip()
        if h and r and t:
            out.append({"h": h, "r": r, "t": t})
    return out


def triples_to_text(triples: list[dict]) -> str:
    return "\n".join(f"{t['h']} {t['r']} {t['t']}" for t in triples)
