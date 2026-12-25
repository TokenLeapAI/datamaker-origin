"""ISO-15924 script filtering stand-in for texieve PreFilter (Appendix A)."""

from __future__ import annotations

import re
import unicodedata

SCRIPT_RANGES: dict[str, list[tuple[int, int]]] = {
    "Latn": [
        (0x0041, 0x005A),
        (0x0061, 0x007A),
        (0x00C0, 0x024F),
        (0x1E00, 0x1EFF),
        (0x2C60, 0x2C7F),
        (0xA720, 0xA7FF),
        (0xAB30, 0xAB6F),
    ],
    "Cher": [(0x13A0, 0x13FF), (0xAB70, 0xABBF)],
    "Cyrl": [(0x0400, 0x052F), (0x2DE0, 0x2DFF), (0xA640, 0xA69F)],
    "Grek": [(0x0370, 0x03FF), (0x1F00, 0x1FFF)],
    "Arab": [(0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
    "Deva": [(0x0900, 0x097F), (0xA8E0, 0xA8FF)],
    "Hang": [(0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F)],
    "Hani": [(0x4E00, 0x9FFF), (0x3400, 0x4DBF)],
}

NEUTRAL_PREFIXES = ("M", "P", "S", "N", "Z", "C")
_WS = re.compile(r"\s+")
_EMPTY_BRACKETS = re.compile(r"[\(\[\{][^\w]+[\)\]\}]", re.UNICODE)


def in_script(ch: str, scripts: list[str]) -> bool:
    code = ord(ch)
    for script in scripts:
        for start, end in SCRIPT_RANGES.get(script, []):
            if start <= code <= end:
                return True
        name = unicodedata.name(ch, "")
        if script == "Latn" and "LATIN" in name:
            return True
        if script == "Cher" and "CHEROKEE" in name:
            return True
    return False


def is_neutral(ch: str) -> bool:
    if ch.isspace():
        return True
    cat = unicodedata.category(ch)
    return cat[:1] in NEUTRAL_PREFIXES


def filter_line(line: str, scripts: list[str]) -> str:
    kept = []
    for ch in line:
        if in_script(ch, scripts) or is_neutral(ch):
            kept.append(ch)
    text = "".join(kept)
    text = _EMPTY_BRACKETS.sub("", text)
    text = _WS.sub(" ", text).strip()
    if not any(in_script(ch, scripts) for ch in text):
        return ""
    return text


def script_filter_text(text: str, scripts: list[str]) -> str:
    lines = []
    for raw in (text or "").splitlines():
        if not raw.strip():
            continue
        filtered = filter_line(raw.strip(), scripts)
        if filtered:
            lines.append(filtered)
    return "\n".join(lines)
