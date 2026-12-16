"""Parse JSON question-answer pairs from LLM responses."""

from __future__ import annotations

import json
import re
from typing import Any


def strip_code_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.split("\n")
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped


def _coerce_qa(obj: Any) -> tuple[str, str] | None:
    if not isinstance(obj, dict):
        return None
    question = obj.get("question")
    answer = obj.get("answer")
    if not isinstance(question, str) or not isinstance(answer, str):
        return None
    question = question.strip()
    answer = answer.strip()
    if not question or not answer:
        return None
    return question, answer


def parse_qa_response(raw: str) -> tuple[str, str]:
    text = strip_code_fences(raw)
    if not text:
        raise ValueError("Empty QA response")

    # Prefer fenced/raw JSON object.
    try:
        parsed = json.loads(text)
        qa = _coerce_qa(parsed)
        if qa is not None:
            return qa
        if isinstance(parsed, list) and parsed:
            qa = _coerce_qa(parsed[0])
            if qa is not None:
                return qa
    except json.JSONDecodeError:
        pass

    # Extract first {...} block.
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        blob = match.group(0)
        try:
            parsed = json.loads(blob)
            qa = _coerce_qa(parsed)
            if qa is not None:
                return qa
        except json.JSONDecodeError:
            # Appendix B sometimes uses single-quoted Python-ish dicts.
            fixed = blob.replace("'", '"')
            try:
                parsed = json.loads(fixed)
                qa = _coerce_qa(parsed)
                if qa is not None:
                    return qa
            except json.JSONDecodeError:
                pass

        q_match = re.search(
            r"['\"]question['\"]\s*:\s*['\"](.+?)['\"]\s*,\s*['\"]answer['\"]\s*:\s*['\"](.+?)['\"]",
            blob,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if q_match:
            question = q_match.group(1).strip()
            answer = q_match.group(2).strip()
            if question and answer:
                return question, answer

    raise ValueError("Could not parse question/answer JSON from response")
