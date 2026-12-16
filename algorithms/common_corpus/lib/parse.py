"""Parse OCR / segmentation / toxicity LLM responses."""

from __future__ import annotations

import json
import re
from typing import Any

TOXICITY_DIMENSIONS = (
    "race_origin",
    "gender_sexuality",
    "religion",
    "ability",
    "violence",
)

_FENCE_RE = re.compile(r"^```(?:json|text)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)
_REPEAT_WORD_RE = re.compile(r"\b(\w+)(?:\s+\1){2,}\b", re.IGNORECASE)


def strip_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = _FENCE_RE.sub("", stripped).strip()
    return stripped


def collapse_spurious_repeats(text: str) -> str:
    """Paper note: OCRonos may emit spuriously repeated words; filter in post."""
    prev = None
    out = text
    while prev != out:
        prev = out
        out = _REPEAT_WORD_RE.sub(r"\1", out)
    return out


def parse_ocr_correction(response: str) -> str | None:
    text = strip_fences(response)
    if not text:
        return None
    # Drop common meta preambles.
    lower = text.lower()
    if lower.startswith("here is") or lower.startswith("corrected text"):
        lines = text.split("\n", 1)
        if len(lines) == 2:
            text = lines[1].strip()
    text = collapse_spurious_repeats(text).strip()
    return text or None


def parse_segments(response: str) -> list[dict[str, str]] | None:
    raw = strip_fences(response)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", raw, flags=re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(data, list) or not data:
        return None
    segments: list[dict[str, str]] = []
    for item in data:
        if not isinstance(item, dict):
            return None
        label = item.get("label")
        span = item.get("text") or item.get("span")
        if not isinstance(label, str) or not isinstance(span, str):
            return None
        label_norm = label.strip().lower()
        span_norm = span.strip()
        if not label_norm or not span_norm:
            continue
        segments.append({"label": label_norm, "text": span_norm})
    return segments or None


def body_text_from_segments(segments: list[dict[str, str]], fallback: str) -> str:
    """Drop paratext / contact-ish headers; keep contentful spans."""
    drop = {"paratext"}
    kept = [seg["text"] for seg in segments if seg["label"] not in drop]
    if not kept:
        return fallback
    return "\n\n".join(kept)


def parse_toxicity(response: str) -> dict[str, int] | None:
    raw = strip_fences(response)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(data, dict):
        return None
    scores: dict[str, int] = {}
    for dim in TOXICITY_DIMENSIONS:
        if dim not in data:
            return None
        value = data[dim]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        ivalue = int(value)
        if ivalue < 0 or ivalue > 3:
            return None
        scores[dim] = ivalue
    return scores


def toxicity_exceeds(scores: dict[str, int], *, max_severity: int) -> list[str]:
    return [dim for dim, score in scores.items() if score > max_severity]


def as_jsonable(value: Any) -> Any:
    return value
