from __future__ import annotations

from lib.parse import ENTITY_TYPES


def locate_span(text: str, span: str, start: int | None, end: int | None) -> tuple[int, int] | None:
    if not span:
        return None
    if start is not None and end is not None and 0 <= start < end <= len(text) and text[start:end] == span:
        return start, end
    idx = text.find(span)
    if idx >= 0:
        return idx, idx + len(span)
    lower = text.lower()
    idx = lower.find(span.lower())
    if idx >= 0:
        return idx, idx + len(span)
    return None


def verify_entities(text: str, entities: list[dict]) -> tuple[list[dict], list[dict]]:
    kept, dropped = [], []
    seen = set()
    for ent in entities:
        etype = str(ent.get("entity_type") or ent.get("type") or "").upper()
        span = str(ent.get("text") or "").strip()
        if etype not in ENTITY_TYPES or not span:
            dropped.append({**ent, "drop_reason": "bad_type_or_empty"})
            continue
        loc = locate_span(text, span, ent.get("start_offset"), ent.get("end_offset"))
        if loc is None:
            dropped.append({**ent, "drop_reason": "span_not_in_source"})
            continue
        start, end = loc
        key = (start, end, etype)
        if key in seen:
            continue
        seen.add(key)
        kept.append(
            {
                "text": text[start:end],
                "start_offset": start,
                "end_offset": end,
                "entity_type": etype,
                "confidence": float(ent.get("confidence") or 0.0),
                "reasoning": ent.get("reasoning") or "",
            }
        )
    return kept, dropped
