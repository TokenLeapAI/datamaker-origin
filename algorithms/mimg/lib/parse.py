from __future__ import annotations

import ast
import json
import re


def parse_question_list(raw: str, limit: int) -> list[str]:
    match = re.search(r"\[.*\]", raw, re.S)
    blob = match.group(0) if match else raw
    try:
        value = ast.literal_eval(blob)
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()][:limit]
    except Exception:
        pass
    lines = [line.strip("-* ").strip() for line in raw.splitlines() if line.strip()]
    return lines[:limit]


def parse_score(raw: str) -> float:
    nums = re.findall(r"\d+(?:\.\d+)?", raw)
    if not nums:
        return 0.0
    values = [float(item) for item in nums if 0 <= float(item) <= 10]
    return values[-1] if values else float(nums[-1])


def parse_ref_score(raw: str) -> int:
    if re.search(r"\b1\b", raw) and not re.search(r"\b0\b", raw.split()[-1] if raw.split() else ""):
        if re.search(r"score\s*[:=]?\s*1", raw, re.I) or raw.strip().endswith("1"):
            return 1
    if re.search(r"score\s*[:=]?\s*0", raw, re.I) or raw.strip().endswith("0"):
        return 0
    return 1 if re.search(r"\b(he|she|they|this|that|it)\b", raw, re.I) else 0


def parse_merged(raw: str) -> dict | None:
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return None
    blob = match.group(0)
    try:
        value = json.loads(blob)
    except Exception:
        try:
            value = ast.literal_eval(blob)
        except Exception:
            return None
    if not isinstance(value, dict):
        return None
    question = value.get("question") or value.get("Question")
    answer = value.get("answer") or value.get("Answer")
    if not question or not answer:
        return None
    return {"question": str(question).strip(), "answer": str(answer).strip()}
