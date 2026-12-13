"""Parse Appendix E.2 Prompt 3 genre-audience JSON."""

from __future__ import annotations

import re
from typing import Any

from lib.json_extract import extract_json_value

_INDEXED_KEY = re.compile(r"(audience|genre)[_\s-]?(\d+)", re.IGNORECASE)
_GENRE_KEYS = ("genre", "Genre")
_AUDIENCE_KEYS = ("audience", "Audience")


def _as_text(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _first_text(record: dict, keys: tuple[str, ...]) -> str | None:
    lowered = {str(key).lower(): value for key, value in record.items()}
    for key in keys:
        text = _as_text(lowered.get(key.lower()))
        if text:
            return text
    return None


def _pairs_from_indexed(data: dict) -> list[tuple[str, str]]:
    slots: dict[int, dict[str, str]] = {}
    for key, value in data.items():
        match = _INDEXED_KEY.fullmatch(str(key).strip())
        text = _as_text(value)
        if match is None or text is None:
            continue
        kind = match.group(1).lower()
        index = int(match.group(2))
        slots.setdefault(index, {})[kind] = text
    pairs: list[tuple[str, str]] = []
    for index in sorted(slots):
        slot = slots[index]
        genre = slot.get("genre")
        audience = slot.get("audience")
        if genre and audience:
            pairs.append((genre, audience))
    return pairs


def _pairs_from_list(items: Any) -> list[tuple[str, str]]:
    if not isinstance(items, list):
        return []
    pairs: list[tuple[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        genre = _first_text(item, _GENRE_KEYS)
        audience = _first_text(item, _AUDIENCE_KEYS)
        if genre and audience:
            pairs.append((genre, audience))
    return pairs


def _longest_nested_list(data: dict) -> list[tuple[str, str]]:
    best: list[tuple[str, str]] = []
    for value in data.values():
        pairs = _pairs_from_list(value)
        if len(pairs) > len(best):
            best = pairs
    return best


def parse_genre_audience_pairs(raw: str, *, expected: int) -> list[tuple[str, str]]:
    """Return up to ``expected`` (genre, audience) pairs.

    Prefers Prompt 3 keys ``genre_i`` / ``audience_i``. If those are missing,
    accepts a list of ``{genre, audience}`` objects.
    """
    if expected < 1:
        raise ValueError("expected must be >= 1")
    try:
        data = extract_json_value(raw)
    except (ValueError, TypeError):
        return []
    pairs: list[tuple[str, str]] = []
    if isinstance(data, dict):
        pairs = _pairs_from_indexed(data)
        if not pairs:
            pairs = _longest_nested_list(data)
    elif isinstance(data, list):
        pairs = _pairs_from_list(data)
    return pairs[:expected]
