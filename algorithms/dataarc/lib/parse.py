"""Parse LLM responses for keywords, samples, and answer tags."""

from __future__ import annotations

import ast
import json
import re
from typing import Any


def parse_keyword_list(response: str) -> list[str]:
    start_idx = response.find("[")
    end_idx = response.find("]")
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        raise ValueError("No list found in keyword response")
    list_str = response[start_idx : end_idx + 1]
    try:
        keywords = ast.literal_eval(list_str)
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"Invalid keyword list: {exc}") from exc
    if not isinstance(keywords, list):
        raise ValueError("Parsed keywords result is not a list")
    cleaned = [str(kw).strip() for kw in keywords if str(kw).strip()]
    if not cleaned:
        raise ValueError("Keyword list is empty")
    return cleaned


def merge_domain_keywords(keywords: list[str], domain: str) -> list[str]:
    merged = list(keywords)
    for kw in re.split(r"[,\s]+", domain):
        token = kw.strip()
        if token and token not in merged:
            merged.append(token)
    return merged


def parse_sample_dict(response: str) -> dict[str, str] | None:
    if not response or not response.strip():
        return None
    text = response.strip()
    # Strip optional markdown fences (```json ... ```)
    fence = re.match(r"^```(?:json|python)?\s*\n?(.*)```\s*$", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    start_idx = text.find("{")
    end_idx = text.rfind("}")
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        return None
    json_str = text[start_idx : end_idx + 1]
    sample: Any = None
    try:
        sample = json.loads(json_str)
    except (json.JSONDecodeError, ValueError):
        try:
            sample = ast.literal_eval(json_str)
        except (ValueError, SyntaxError):
            # Last resort: models sometimes emit slightly invalid JSON with trailing commas
            try:
                repaired = re.sub(r",\s*}", "}", json_str)
                repaired = re.sub(r",\s*]", "]", repaired)
                sample = json.loads(repaired)
            except (json.JSONDecodeError, ValueError):
                return None
    if not isinstance(sample, dict):
        return None
    if "input" not in sample or "output" not in sample:
        return None
    inp = sample["input"]
    out = sample["output"]
    if not isinstance(inp, str) or not inp.strip():
        return None
    if not isinstance(out, str) or not out.strip():
        return None
    return {"input": inp.strip(), "output": out.strip()}


def extract_answer(text: str, tag: str) -> str | None:
    """Extract final answer after a marker (e.g. ####) or between XML-style tags."""
    if not tag:
        return text.strip() if text else None
    if tag not in text:
        return None
    if tag.startswith("<") and tag.endswith(">") and len(tag) > 2:
        tag_name = tag[1:-1]
        closing = f"</{tag_name}>"
        start_idx = text.find(tag)
        content_start = start_idx + len(tag)
        end_idx = text.find(closing, content_start)
        if end_idx != -1:
            return text[content_start:end_idx].strip()
        return text[content_start:].strip()
    parts = text.split(tag, 1)
    if len(parts) > 1:
        return parts[1].strip()
    return None


def answers_match(
    predicted: str,
    ground_truth: str,
    *,
    numeric_tolerance: float | None,
) -> bool:
    pred = predicted.strip()
    gt = ground_truth.strip()
    if numeric_tolerance is not None and numeric_tolerance > 0:
        try:
            return abs(float(pred) - float(gt)) < numeric_tolerance
        except (ValueError, TypeError):
            pass
    return pred == gt


def format_output_instruction(output_instruction: str, answer_instruction: str) -> str:
    if not answer_instruction.strip():
        return output_instruction
    if not output_instruction.strip():
        return answer_instruction
    return f"{output_instruction} {answer_instruction}"
