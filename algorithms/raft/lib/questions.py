"""Parse synthetic questions from RAFT question-generation responses."""

from __future__ import annotations

import re

_LIST_PREFIX = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+")


def strip_question_line(line: str) -> str:
    """Strip list markers / wrapping quotes from one question line (source ``strip_str`` spirit)."""
    cleaned = line.strip()
    cleaned = _LIST_PREFIX.sub("", cleaned)
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'"}:
        cleaned = cleaned[1:-1].strip()
    return cleaned


def parse_questions(raw: str, *, expected: int | None = None) -> list[str]:
    """Split model output into question strings.

    Mirrors ``generate_instructions_gen``: newline split, keep lines with ≥1 alphabetic char.
    """
    if not raw or not raw.strip():
        return []
    questions: list[str] = []
    for line in raw.splitlines():
        q = strip_question_line(line)
        if not q:
            continue
        if not any(ch.isalpha() for ch in q):
            continue
        questions.append(q)
    if expected is not None and expected > 0 and len(questions) > expected:
        questions = questions[:expected]
    return questions
