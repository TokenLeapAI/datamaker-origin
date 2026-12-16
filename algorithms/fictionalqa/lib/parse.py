"""Response parsers for FictionalQA stages."""

from __future__ import annotations

import json
import re
from typing import Any

import yaml

FICTSHEET_SECTIONS = ("Entities", "Events", "Locations", "Times", "Reasons")
REQUIRED_QA_FIELDS = ("fict", "question", "span_answer", "natural_answer")


def _as_plain_str(value: Any) -> str:
    if isinstance(value, list):
        parts = [_as_plain_str(item) for item in value]
        return "; ".join(part for part in parts if part)
    if value is None:
        return ""
    return str(value).strip()


def parse_seed_response(text: str) -> str:
    cleaned = text.strip()
    if "*" in cleaned:
        cleaned = cleaned.split("*", 1)[1]
    if "\nDEL" in cleaned:
        cleaned = cleaned.split("\nDEL")[0]
    elif cleaned.endswith("DEL"):
        cleaned = cleaned[: -len("DEL")]
    cleaned = cleaned.replace("\n", " ").strip()
    return cleaned


def parse_fictsheet_sections(text: str) -> dict[str, str]:
    result = {section.lower(): "" for section in FICTSHEET_SECTIONS}
    pattern = re.compile(
        r"(Entities|Events|Locations|Times|Reasons)\s*:\s*",
        flags=re.IGNORECASE,
    )
    matches = list(pattern.finditer(text))
    if not matches:
        return result
    for index, match in enumerate(matches):
        key = match.group(1).capitalize()
        if key == "Entities":
            key = "Entities"
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        result[key.lower()] = text[start:end].strip()
    return result


def parse_qa_yaml(response: str) -> list[dict[str, str]]:
    content = response.strip()
    if "```" in content:
        fence = re.search(r"```(?:yaml|yml)?\s*(.*?)```", content, flags=re.DOTALL | re.IGNORECASE)
        if fence:
            content = fence.group(1).strip()
    content = content.replace("natural\n_answer", "natural_answer")
    try:
        data = yaml.safe_load(content)
    except yaml.YAMLError:
        return []
    if not isinstance(data, list):
        return []

    parsed: list[dict[str, str]] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        # Upstream edge-case aliases
        if "span" in item and "span_answer" not in item:
            item["span_answer"] = item["span"]
        if "natural" in item and "natural_answer" not in item:
            item["natural_answer"] = item["natural"]
        if "natural answer" in item and "natural_answer" not in item:
            item["natural_answer"] = item["natural answer"]
        row = {field: _as_plain_str(item.get(field)) for field in REQUIRED_QA_FIELDS}
        if all(row.values()):
            parsed.append(row)
    return parsed


def parse_grade_response(text: str) -> tuple[str, bool | None]:
    unknown = "UNKNOWN_ANSWER" in text.upper()
    if unknown and "GRADE:" not in text.upper():
        return "UNKNOWN_ANSWER", False

    match = re.search(
        r"Reasoning:\s*(.*?)\s*Grade:\s*(CORRECT|INCORRECT)\b",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if match:
        reasoning = match.group(1).strip()
        is_correct = match.group(2).upper() == "CORRECT"
        return reasoning, is_correct

    grade_only = re.search(r"Grade:\s*(CORRECT|INCORRECT)\b", text, flags=re.IGNORECASE)
    if grade_only:
        return text.strip(), grade_only.group(1).upper() == "CORRECT"
    return text.strip(), None


def parse_mcq_distractors(response: str) -> list[str]:
    content = response.strip()
    fence = re.search(r"```(?:json|yaml|yml)?\s*(.*?)```", content, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        content = fence.group(1).strip()

    data: Any = None
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        try:
            data = yaml.safe_load(content)
        except yaml.YAMLError:
            data = None

    distractors: list[str] = []
    if isinstance(data, dict) and "distractors" in data:
        data = data["distractors"]
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                text = _as_plain_str(item.get("distractor") or item.get("text") or item.get("answer"))
            else:
                text = _as_plain_str(item)
            if text:
                distractors.append(text)

    if len(distractors) >= 3:
        return distractors[:3]

    # Fallback: lines like "1. ..." or "- ..."
    for line in response.splitlines():
        line = line.strip()
        match = re.match(r"^(?:[-*]|\d+[.)])\s*(.+)$", line)
        if match:
            candidate = match.group(1).strip().strip('"')
            if candidate and not candidate.lower().startswith("reasoning"):
                distractors.append(candidate)
    return distractors[:3]
