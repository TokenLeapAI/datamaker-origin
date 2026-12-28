from __future__ import annotations

import ast
import re


def parse_span(raw: str) -> str:
    text = (raw or "").strip().strip("`")
    if text.lower().startswith("assistant:"):
        text = text.split(":", 1)[1].strip()
    return text.splitlines()[0].strip().strip('"')


def parse_ner(raw: str) -> list[tuple[str, str]]:
    text = raw or ""
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        payload = ast.literal_eval(text[start : end + 1])
    except (SyntaxError, ValueError):
        payload = re.findall(r'\("([^"]+)",\s*"([^"]+)"\)', text)
    out = []
    for item in payload:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            out.append((str(item[0]), str(item[1])))
    return out
