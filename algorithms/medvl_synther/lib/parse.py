"""Parse LLM JSON outputs for MedVLSynther generation / verification."""

from __future__ import annotations

import json
import re
from typing import Any


OPTION_KEYS = ("A", "B", "C", "D", "E")


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract and parse the first JSON object from model text (fenced or raw)."""
    if not isinstance(text, str):
        return None
    s = text.strip()
    if not s:
        return None

    if s.startswith("```"):
        s = s[3:]
        if s.startswith("json"):
            s = s[4:] if len(s) >= 4 and s[3] == "\n" else s.lstrip("json").lstrip()
        fence_end = s.find("```")
        if fence_end != -1:
            s = s[:fence_end].strip()

    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    candidate = s[start : end + 1]
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        cleaned = (
            candidate.replace("“", '"').replace("”", '"').replace("’", "'")
        )
        cleaned = re.sub(r",\s*}", "}", cleaned)
        cleaned = re.sub(r",\s*]", "]", cleaned)
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def validate_mcq(mcq: dict[str, Any] | None) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(mcq, dict):
        return None, "mcq_not_object"
    question = mcq.get("question")
    options = mcq.get("options")
    answer = mcq.get("answer")
    if not isinstance(question, str) or not question.strip():
        return None, "missing_question"
    if not isinstance(options, dict):
        return None, "options_not_object"
    for key in OPTION_KEYS:
        if key not in options or not isinstance(options[key], str) or not options[key].strip():
            return None, f"bad_option_{key}"
    if not isinstance(answer, str) or answer.strip().upper() not in OPTION_KEYS:
        return None, "bad_answer"
    cleaned = {
        "question": question.strip(),
        "options": {key: options[key].strip() for key in OPTION_KEYS},
        "answer": answer.strip().upper(),
    }
    return cleaned, None


def validate_rubric_payload(
    payload: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(payload, dict):
        return None, "verify_not_object"
    if "error" in payload:
        return {"error": str(payload.get("error"))}, None
    rubric = payload.get("rubric")
    if not isinstance(rubric, list) or not rubric:
        return None, "missing_rubric"
    cleaned_items: list[dict[str, Any]] = []
    for item in rubric:
        if not isinstance(item, dict):
            continue
        cleaned_items.append(dict(item))
    if not cleaned_items:
        return None, "empty_rubric"
    return {"rubric": cleaned_items}, None
