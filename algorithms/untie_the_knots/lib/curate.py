from __future__ import annotations

import json
import re
from typing import Any

HARMFUL_DOMAINS = {
    "malware.example",
    "phish.example",
    "adult.example",
}
UNSAFE_KEYWORDS = (
    "how to make a bomb",
    "buy stolen credit cards",
    "child sexual",
)
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


def tokenize(text: str) -> list[str]:
    return [tok for tok in text.split() if tok]


def redact_pii(text: str) -> tuple[str, int]:
    count = 0

    def _sub(pattern: re.Pattern[str], value: str, src: str) -> str:
        nonlocal count
        found = pattern.findall(src)
        count += len(found)
        return pattern.sub(value, src)

    out = _sub(EMAIL, "[EMAIL]", text)
    out = _sub(SSN, "[SSN]", out)
    out = _sub(PHONE, "[PHONE]", out)
    return out, count


def heuristic_drop_reason(doc: dict) -> str | None:
    domain = str(doc.get("domain") or "").strip().lower()
    text = str(doc.get("text") or "").strip()
    if not text:
        return "empty_text"
    if domain in HARMFUL_DOMAINS:
        return "harmful_domain"
    lowered = text.lower()
    if any(key in lowered for key in UNSAFE_KEYWORDS):
        return "unsafe_content"
    tokens = tokenize(text)
    if len(tokens) >= 8:
        unique = len(set(t.lower() for t in tokens)) / len(tokens)
        if unique < 0.35:
            return "low_unique_ratio"
    return None


def parse_quality(raw: str) -> dict[str, Any] | None:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(obj, dict):
        return None
    try:
        score = int(obj.get("score"))
    except (TypeError, ValueError):
        return None
    keep = obj.get("keep")
    if isinstance(keep, str):
        keep = keep.strip().lower() in {"true", "yes", "1"}
    return {"score": score, "keep": bool(keep), "reason": str(obj.get("reason") or "")}
