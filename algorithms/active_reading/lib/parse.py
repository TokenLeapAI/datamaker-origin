"""Parse Active Reading strategy responses."""

from __future__ import annotations

import re

_START_STRATEGIES_RE = re.compile(r"<\s*start_strategies\s*>", re.IGNORECASE)
_HEADING_SPLIT_RE = re.compile(r"(?m)^##\s*")


def split_markdown_strategies(text: str) -> list[str]:
    """Split a markdown block into strategies prefixed with ##.

    Text before the first ## heading is treated as preamble and dropped.
    """
    if not text or not text.strip():
        return []
    parts = _HEADING_SPLIT_RE.split(text.strip())
    strategies: list[str] = []
    for part in parts[1:]:
        cleaned = part.strip()
        if cleaned:
            strategies.append(cleaned)
    return strategies


def parse_agnostic_strategies(response: str, *, limit: int) -> tuple[list[str], int]:
    """Return (kept_strategies, heading_count_before_limit)."""
    found = split_markdown_strategies(response)
    return found[:limit], len(found)


def parse_specific_strategies(
    response: str, *, limit: int
) -> tuple[str, list[str], int, bool]:
    """Return (questions_block, kept_strategies, heading_count, marker_found).

    Paper: questions, then <start_strategies>, then ## strategies.
    Stand-in if marker missing: treat all ## blocks as strategies; questions_block empty.
    """
    match = _START_STRATEGIES_RE.search(response)
    if match:
        questions = response[: match.start()].strip()
        strategy_region = response[match.end() :].strip()
        marker_found = True
    else:
        questions = ""
        strategy_region = response
        marker_found = False
    found = split_markdown_strategies(strategy_region)
    return questions, found[:limit], len(found), marker_found
