from __future__ import annotations

import json
import re
from typing import Any

HSS_DOMAINS = {
    "Philosophy",
    "Economics",
    "Law",
    "Politics",
    "Sociology",
    "Health and Nursing",
    "Geography",
    "Education",
    "Sports",
    "Literature",
    "History",
    "Management",
    "Arts",
    "Psychology",
}


def extract_json(text: str) -> Any:
    blob = (text or "").strip()
    if blob.startswith("```"):
        blob = re.sub(r"^```(?:json)?\s*|\s*```$", "", blob, flags=re.IGNORECASE).strip()
    candidates = [blob]
    start = blob.find("{")
    end = blob.rfind("}")
    if start != -1 and end > start:
        candidates.append(blob[start : end + 1])
    last_error = None
    for candidate in candidates:
        for variant in (candidate, re.sub(r",\s*}", "}", candidate)):
            try:
                return json.loads(variant)
            except json.JSONDecodeError as exc:
                last_error = exc
    raise ValueError(f"no JSON object: {last_error}")


def parse_domain(text: str) -> tuple[str, int]:
    data = extract_json(text)
    domain = str(data.get("Domain Types") or data.get("domain") or "").strip()
    conf = int(data.get("Confidence") or data.get("confidence") or 0)
    return domain, conf


def parse_quality(text: str) -> dict:
    data = extract_json(text)
    if not isinstance(data, dict):
        raise ValueError("quality is not an object")
    return data


def parse_refined(text: str) -> str:
    data = extract_json(text)
    refined = data.get("text") or data.get("refined_text") or ""
    refined = str(refined).strip()
    if not refined:
        raise ValueError("empty refined text")
    return refined


def parse_judge(text: str) -> tuple[int, str]:
    try:
        data = extract_json(text)
        score = int(data.get("Score") or data.get("score") or 0)
        reason = str(data.get("Reason") or data.get("reason") or "")
        return score, reason
    except Exception:
        match = re.search(r'"(?:Score|score)"\s*:\s*(\d+)', text or "")
        if not match:
            raise
        return int(match.group(1)), (text or "")[:400]


def parse_instruction(text: str) -> tuple[str, str]:
    data = extract_json(text)
    instruction = str(data.get("Instruction") or "").strip()
    persona = str(data.get("Persona") or "").strip()
    if not instruction:
        raise ValueError("empty instruction")
    return instruction, persona


def sanitize_instruction(text: str) -> str:
    replacements = {
        "original document": "requested document",
        "original text": "requested text",
        "source document": "requested document",
        "the above content": "the required content",
    }
    out = text or ""
    for old, new in replacements.items():
        out = out.replace(old, new).replace(old.title(), new)
    return out


def parse_qa(text: str) -> tuple[int, str]:
    try:
        data = extract_json(text)
        score = int(data.get("score") or data.get("Score") or 0)
        reason = str(data.get("reason") or data.get("Reason") or "")
        return score, reason
    except Exception:
        match = re.search(r'"(?:score|Score)"\s*:\s*(\d+)', text or "")
        if not match:
            raise
        return int(match.group(1)), (text or "")[:400]
