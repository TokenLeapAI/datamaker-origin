"""Fiction / question ID helpers (from upstream idutils)."""

from __future__ import annotations

import re


def make_event_id(index: int) -> str:
    return f"{index:03d}"


def make_fiction_id(event_id: str, style: str, num: int) -> str:
    return f"event_{event_id}_style_{style}_num_{num:03d}"


def make_question_id(fiction_id: str, question_num: int) -> str:
    return f"{fiction_id}_question_{question_num:03d}"


def parse_fiction_string_id(fiction_id: str) -> tuple[str, str, str]:
    match = re.match(r"event_(\d+)_style_(.+)_num_(\d+)", fiction_id)
    if not match:
        raise ValueError(f"Invalid fiction_id: {fiction_id}")
    return match.group(1), match.group(2), match.group(3)


def parse_question_string_id(question_id: str) -> tuple[str, str, str]:
    match = re.match(r"(event_(\d+)_style_(.+)_num_(\d+))_question_(\d+)", question_id)
    if not match:
        raise ValueError(f"Invalid question_id: {question_id}")
    fiction_id = match.group(1)
    event_id = match.group(2)
    question_num = match.group(5)
    return fiction_id, event_id, question_num
