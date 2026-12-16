"""Read a reformulation response (Appendix E.2 Prompt 2 / Figure 14)."""

from __future__ import annotations

import re

from lib.json_extract import extract_json_value, strip_markdown_fence

_STRING_FIELDS = ("rewritten_text", "reformulated_text", "text", "output", "rewritten")
_LEADING_LABEL = re.compile(
    r"(?i)^(rewritten text|reformulated text|polished text)\s*:\s*"
)


def parse_reformulation(raw: str) -> str | None:
    """Return the rewritten document, or None if the response is empty.

    The paper does not wrap the rewrite in JSON. A JSON object is unwrapped
    only when it carries a single obvious text field.
    """
    text = strip_markdown_fence(raw)
    if not text:
        return None
    if text.startswith("{") or text.startswith("["):
        unwrapped = _unwrap_json_text(text)
        if unwrapped:
            text = unwrapped
    text = _LEADING_LABEL.sub("", text).strip()
    return text or None


def _unwrap_json_text(text: str) -> str | None:
    try:
        data = extract_json_value(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    lowered = {str(key).lower(): value for key, value in data.items()}
    for key in _STRING_FIELDS:
        value = lowered.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    strings = [
        value.strip()
        for value in data.values()
        if isinstance(value, str) and len(value.strip()) > 40
    ]
    if len(strings) == 1:
        return strings[0]
    return None
