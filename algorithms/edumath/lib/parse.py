from __future__ import annotations

import re
from typing import Any


def parse_mwp(text: str) -> dict[str, str] | None:
    raw = (text or "").strip()
    if "Solution:" not in raw:
        return None
    before, solution = raw.split("Solution:", 1)
    question = before.split("Question:", 1)[-1].strip() if "Question:" in before else before.strip()
    solution = solution.strip()
    if not question or "The final answer is" not in solution:
        return None
    return {"question": question, "solution": solution}


def parse_solution_block(text: str) -> str | None:
    raw = (text or "").strip()
    if "Corrected Solution:" in raw:
        raw = raw.split("Corrected Solution:", 1)[1].strip()
    elif "Solution:" in raw:
        raw = raw.split("Solution:", 1)[1].strip()
    if "The final answer is" not in raw:
        return None
    return raw


def parse_yes_no(text: str) -> bool | None:
    raw = (text or "").strip()
    if not raw:
        return None
    first = re.split(r"[\s.:]+", raw, maxsplit=1)[0].strip("*").lower()
    if first in {"yes", "no"}:
        return first == "yes"
    match = re.search(r"(?:^|\n)\s*(?:\*\*)?(yes|no)(?:\*\*)?\b", raw, re.I)
    if match:
        return match.group(1).lower() == "yes"
    match = re.search(r"\b(yes|no)\b", raw, re.I)
    if not match:
        return None
    return match.group(1).lower() == "yes"


def mac_from_judge(text: str) -> tuple[bool, dict[str, Any]]:
    yn = parse_yes_no(text)
    mac = bool(yn)
    return mac, {"mac": mac, "reason": (text or "")[:400]}


def normalize_question(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())
