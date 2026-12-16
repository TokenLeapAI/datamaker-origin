from __future__ import annotations
import json, re
from typing import Any

_THINK=re.compile(r"(?is)<(?:think|thinking|reasoning)>.*?</(?:think|thinking|reasoning)>")
_JSON_BLOCK=re.compile(r"```json\s*(.*?)```", re.DOTALL|re.IGNORECASE)

def strip_think(text: str) -> str:
    return _THINK.sub("", text or "").strip()

def extract_json_value(raw: str) -> Any:
    text = strip_think(raw)
    blocks = _JSON_BLOCK.findall(text)
    for block in reversed(blocks):
        try:
            return json.loads(block.strip())
        except Exception:
            continue
    # brace scan
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end+1])
        except Exception:
            pass
    raise ValueError("no json object")
