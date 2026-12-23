from __future__ import annotations

import json
import re
from typing import Any


def clip01(value: Any, default: float = 0.5) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number > 1.0:
        number = number / 100.0 if number <= 100.0 else 1.0
    return max(0.0, min(1.0, number))


def extract_json_obj(raw: str) -> dict | None:
    text = (raw or "").strip()
    if not text:
        return None
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        try:
            obj = json.loads(fence.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    end = text.rfind("}")
    while end >= 0:
        start = text.rfind("{", 0, end)
        while start >= 0:
            try:
                obj = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                start = text.rfind("{", 0, start)
                continue
            if isinstance(obj, dict):
                return obj
            start = text.rfind("{", 0, start)
        end = text.rfind("}", 0, end)
    return None


SCORE_KEYS = ("ins_1", "inp_1", "inp_2", "out_0", "out_1", "out_2", "out_3")


def parse_eval(raw: str) -> dict | None:
    obj = extract_json_obj(raw)
    if not obj:
        return None
    scores = {key: clip01(obj.get(key), 0.0) for key in SCORE_KEYS}
    return {"hpred": clip01(obj.get("hpred", obj.get("uncertainty")), 0.5), "scores": scores}


def parse_sample_json(raw: str, fallback: dict) -> dict:
    obj = extract_json_obj(raw)
    if not obj:
        return dict(fallback)
    out = dict(fallback)
    for key in ("instruction", "input", "output"):
        if key in obj and obj[key] is not None:
            out[key] = str(obj[key])
    return out
