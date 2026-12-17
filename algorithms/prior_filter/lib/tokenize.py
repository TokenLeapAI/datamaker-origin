from __future__ import annotations
import re
from typing import List

_WS = re.compile(r"\s+")
_WORD = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")

def tokenize(text: str, mode: str = "whitespace") -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    if mode == "whitespace":
        return [t for t in _WS.split(text) if t]
    if mode == "word":
        return _WORD.findall(text)
    raise ValueError(f"unknown tokenizer mode: {mode}")
