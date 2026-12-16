"""Quality filters from repo ``utils.filter_sepcial_pattern``."""

from __future__ import annotations

from typing import Any


def filter_special_pattern(
    doc_list: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Drop empty request/response or apology-style refusals.

    Returns (kept, deleted_count).
    """
    kept: list[dict[str, Any]] = []
    deleted = 0
    for doc in doc_list:
        request = doc.get("request")
        response = doc.get("response")
        if not isinstance(request, str) or not request.strip():
            deleted += 1
            continue
        if not isinstance(response, str) or not response.strip():
            deleted += 1
            continue
        stripped = response.lstrip()
        if stripped.startswith("I'm sorry") or stripped.startswith("I apologize"):
            deleted += 1
            continue
        kept.append(doc)
    return kept, deleted
