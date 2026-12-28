from __future__ import annotations


MARKER = "♦"


def insert_marker(text: str, start: int, end: int, index: int) -> tuple[str, int]:
    if not (0 <= start < end <= len(text)):
        raise ValueError("span out of range")
    if not (start <= index < end):
        raise ValueError("marker outside span")
    marked = text[:index] + MARKER + text[index:]
    return marked, index


def expand_to_tokens(text: str, start: int, end: int) -> tuple[int, int]:
    while start > 0 and not text[start - 1].isspace():
        start -= 1
    while end < len(text) and not text[end].isspace() and text[end] not in ".,;:":
        end += 1
    return start, end


def span_covers_marker(text: str, span_text: str, marker_index: int) -> tuple[int, int] | None:
    search_from = 0
    while True:
        found = text.find(span_text, search_from)
        if found < 0:
            return None
        end = found + len(span_text)
        if found <= marker_index < end:
            return found, end
        search_from = found + 1
