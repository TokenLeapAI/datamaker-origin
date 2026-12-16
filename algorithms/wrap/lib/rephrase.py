"""Style assignment and rephrase response parsing for WRAP."""

from __future__ import annotations

from typing import Any


REFUSAL_MARKERS = (
    "i cannot",
    "i can't",
    "as an ai",
    "i'm unable",
    "i am unable",
    "sorry, but i",
)


def preview_text(text: str, *, max_len: int = 60) -> str:
    stripped = text.strip()
    if len(stripped) <= max_len:
        return stripped
    return stripped[:max_len] + "..."


def assign_styles(
    docs: list[dict],
    *,
    styles: list[str],
    styles_per_doc: int,
) -> list[dict[str, Any]]:
    """Round-robin assign WRAP styles so the pool stays diverse across docs."""
    if styles_per_doc < 1:
        raise ValueError("styles_per_doc must be >= 1")
    if styles_per_doc > len(styles):
        raise ValueError("styles_per_doc cannot exceed len(styles)")

    assignments: list[dict[str, Any]] = []
    cursor = 0
    for doc in docs:
        chosen: list[str] = []
        for _ in range(styles_per_doc):
            chosen.append(styles[cursor % len(styles)])
            cursor += 1
        for style in chosen:
            assignments.append(
                {
                    "id": doc["id"],
                    "text": doc["text"],
                    "style": style,
                }
            )
    return assignments


def _strip_fences(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.split("\n")
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    return stripped


def _normalize_for_compare(text: str) -> str:
    return " ".join(text.lower().split())


def parse_rephrase_response(raw: str, *, source_text: str) -> str:
    text = _strip_fences(raw)
    if not text:
        raise ValueError("Empty rephrase response")
    lower = text.lower()
    if any(marker in lower[:200] for marker in REFUSAL_MARKERS):
        raise ValueError("Response looks like a refusal")
    if _normalize_for_compare(text) == _normalize_for_compare(source_text):
        raise ValueError("Rephrase equals source text")
    if len(text) < 20:
        raise ValueError("Rephrase too short")
    return text
