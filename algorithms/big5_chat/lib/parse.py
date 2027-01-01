from __future__ import annotations

import re


def first_n_words(text: str, n: int) -> str:
    words = re.findall(r"\S+", text.strip())
    return " ".join(words[:n])


def parse_level(raw: str) -> str:
    match = re.search(r"Level\s*:\s*(high|low)", raw, re.I)
    if match:
        return match.group(1).lower()
    lowered = raw.lower()
    if "high" in lowered and "low" not in lowered:
        return "high"
    if "low" in lowered and "high" not in lowered:
        return "low"
    return "unknown"


def clean_reply(raw: str) -> str:
    text = raw.strip().strip('"')
    text = re.sub(r"^(Speaker Y\s*:)\s*", "", text, flags=re.I)
    return text.strip()
