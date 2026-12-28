from __future__ import annotations

import json
import re
from typing import Any

STOP = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are",
    "was", "were", "be", "as", "by", "at", "from", "that", "this", "it", "its", "their",
}


def extract_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        return obj if isinstance(obj, dict) else None


def parse_turn(raw: str) -> dict[str, str] | None:
    obj = extract_json(raw)
    if not obj:
        return None
    question = str(obj.get("question") or obj.get("Question") or "").strip()
    answer = str(obj.get("answer") or obj.get("Answer") or "").strip()
    cot = str(obj.get("cot") or obj.get("reasoning") or obj.get("rationale") or "").strip()
    if not question or not answer:
        return None
    return {"question": question, "answer": answer, "cot": cot}


def tokens(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[A-Za-z0-9']+", text.lower()) if tok not in STOP and len(tok) > 2}


def grounded(answer: str, context: str) -> bool:
    return bool(tokens(answer) & tokens(context))


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))
