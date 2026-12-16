"""Helpers for RAFT chain-of-thought answers."""

from __future__ import annotations

import re

_FINAL_ANSWER = re.compile(r":\s*(.+)\s*$", re.DOTALL)


def parse_cot_answer(raw: str) -> str | None:
    """Return cleaned CoT text, or None if empty."""
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    return text


def extract_final_answer(cot_answer: str) -> str | None:
    """Extract succinct final answer after the last ``:`` marker (format.py stand-in)."""
    if not cot_answer or not cot_answer.strip():
        return None
    match = _FINAL_ANSWER.search(cot_answer.strip())
    if not match:
        return None
    answer = match.group(1).strip()
    return answer or None
