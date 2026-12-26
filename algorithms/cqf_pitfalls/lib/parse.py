from __future__ import annotations

import re

EXTRACT_SCORE_PATTERN = re.compile(
    r"(?:Educational score:|a .*score of|it scored|rate .*a)\s*([0-5])",
    re.IGNORECASE,
)


def parse_educational_score(raw: str) -> int | None:
    match = EXTRACT_SCORE_PATTERN.search(raw or "")
    if not match:
        return None
    score = int(match.group(1))
    if 0 <= score <= 5:
        return score
    return None


def clean_rephrase(raw: str) -> str:
    text = (raw or "").strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.strip("`")
        if "\n" in text:
            text = text.split("\n", 1)[1]
    return text.strip()
