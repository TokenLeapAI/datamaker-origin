from __future__ import annotations

import re


def parse_quality(raw: str) -> float:
    match = re.search(r"Quality\s*:\s*([0-9]+(?:\.[0-9]+)?)", raw, re.I)
    if match:
        return max(0.0, min(5.0, float(match.group(1))))
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*$", raw.strip())
    if match:
        return max(0.0, min(5.0, float(match.group(1))))
    return 2.5


def extract_response(raw: str) -> str:
    text = raw.strip()
    if "### Response:" in text:
        text = text.split("### Response:")[-1]
    if "### Instruction:" in text:
        text = text.split("### Instruction:")[0]
    return text.strip()
