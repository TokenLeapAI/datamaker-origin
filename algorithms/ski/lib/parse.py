"""Parse Ski LLM responses for questions and interleaved QA."""

from __future__ import annotations

import json
import re
from typing import Any

_LIST_MARKER = re.compile(r"^\s*(?:[-*]|\d+[.)])\s*")
_JSON_ARRAY = re.compile(r"\[[\s\S]*\]")


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.split("\n")
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped


def _clean_question_line(line: str) -> str:
    text = line.strip().strip('"').strip("'").strip()
    text = _LIST_MARKER.sub("", text).strip()
    # Upstream: ``i.split(".")[1] if "." in i`` for ``1. question``
    if re.match(r"^\d+\.", text):
        text = text.split(".", 1)[1].strip()
    return text.strip().strip('"').strip("'").strip()


def parse_questions(raw: str, *, expected: int | None = None) -> list[str]:
    """Parse newline / JSON-list questions from fine-grained synthesis."""
    text = _strip_code_fence(raw)
    questions: list[str] = []

    # Prefer a JSON string array when present.
    array_match = _JSON_ARRAY.search(text)
    if array_match:
        try:
            parsed = json.loads(array_match.group(0))
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, str):
                        cleaned = _clean_question_line(item)
                        if cleaned:
                            questions.append(cleaned)
                    elif isinstance(item, dict):
                        q = item.get("q") or item.get("question")
                        if isinstance(q, str) and q.strip():
                            questions.append(q.strip())
                if questions:
                    if expected is not None:
                        return questions[:expected]
                    return questions
        except json.JSONDecodeError:
            pass

    for line in text.splitlines():
        cleaned = _clean_question_line(line)
        if not cleaned:
            continue
        if cleaned.lower() in {"##questions:", "##questions", "questions:"}:
            continue
        if not any(ch.isalpha() for ch in cleaned):
            continue
        questions.append(cleaned)

    if expected is not None:
        return questions[:expected]
    return questions


def parse_qa_pairs(raw: str, *, expected: int | None = None) -> list[dict[str, str]]:
    """Parse interleaved ``[{"q","a"}, ...]`` responses."""
    text = _strip_code_fence(raw)
    pairs: list[dict[str, str]] = []

    array_match = _JSON_ARRAY.search(text)
    payload: Any = None
    if array_match:
        try:
            payload = json.loads(array_match.group(0))
        except json.JSONDecodeError:
            payload = None
    if payload is None:
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            return []

    if not isinstance(payload, list):
        return []

    for item in payload:
        if not isinstance(item, dict):
            continue
        question = item.get("q", item.get("question"))
        answer = item.get("a", item.get("answer"))
        if not isinstance(question, str) or not question.strip():
            continue
        if not isinstance(answer, str) or not answer.strip():
            continue
        pairs.append({"q": question.strip(), "a": answer.strip()})

    if expected is not None:
        return pairs[:expected]
    return pairs
