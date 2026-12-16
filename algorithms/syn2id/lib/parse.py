"""Parse Appendix C LLM outputs for keywords, queries, and QA pairs."""

from __future__ import annotations

import re


_DASH_ITEM = re.compile(r"^\s*[-*]\s+(.*\S)\s*$")
_QA_INLINE = re.compile(
    r"^\s*[-*]\s*Query:\s*(.*?)\s*Answer:\s*(.*?)\s*$",
    re.IGNORECASE,
)
_QA_QUERY_ONLY = re.compile(r"^\s*[-*]?\s*Query:\s*(.*\S)\s*$", re.IGNORECASE)
_QA_ANSWER_ONLY = re.compile(r"^\s*Answer:\s*(.*\S)\s*$", re.IGNORECASE)


def parse_dash_list(text: str) -> list[str]:
    """Extract Markdown '- item' lines; skip empty / heading-only lines."""
    items: list[str] = []
    for line in text.split("\n"):
        match = _DASH_ITEM.match(line.strip("\r"))
        if not match:
            continue
        item = match.group(1).strip()
        if not item:
            continue
        # Skip accidental prompt echoes that are not content.
        if item.lower().startswith("#"):
            continue
        items.append(item)
    return items


def parse_keywords(text: str) -> list[str]:
    return parse_dash_list(text)


def keywords_to_identifier(keywords: list[str], *, chunk_id: str) -> str:
    """Join keywords into a semantic identifier; disambiguate with chunk_id."""
    cleaned = [kw.strip(" -") for kw in keywords if kw.strip()]
    if not cleaned:
        raise ValueError("keywords list is empty")
    base = " | ".join(cleaned)
    return f"{base} #{chunk_id}"


def parse_queries(text: str, *, limit: int | None = None) -> list[str]:
    queries = parse_dash_list(text)
    # Drop lines that look like QA leftovers.
    filtered = [
        q
        for q in queries
        if not q.lower().startswith("query:") and not q.lower().startswith("answer:")
    ]
    if limit is not None:
        filtered = filtered[:limit]
    return filtered


def parse_preference_qa(text: str, *, limit: int | None = None) -> list[tuple[str, str]]:
    """Parse '- Query: ... Answer: ...' items (inline or two-line)."""
    pairs: list[tuple[str, str]] = []
    pending_query: str | None = None
    for raw_line in text.split("\n"):
        line = raw_line.strip("\r").strip()
        if not line:
            continue
        inline = _QA_INLINE.match(line)
        if inline:
            query = inline.group(1).strip()
            answer = inline.group(2).strip()
            if query and answer:
                pairs.append((query, answer))
            pending_query = None
            continue
        query_only = _QA_QUERY_ONLY.match(line)
        if query_only:
            pending_query = query_only.group(1).strip()
            continue
        answer_only = _QA_ANSWER_ONLY.match(line)
        if answer_only and pending_query:
            answer = answer_only.group(1).strip()
            if answer:
                pairs.append((pending_query, answer))
            pending_query = None
            continue
        # Fallback: dash line containing both markers without strict spacing.
        lower = line.lower()
        if "query:" in lower and "answer:" in lower:
            q_pos = lower.find("query:")
            a_pos = lower.find("answer:")
            if 0 <= q_pos < a_pos:
                query = line[q_pos + len("query:") : a_pos].strip(" -")
                answer = line[a_pos + len("answer:") :].strip()
                if query and answer:
                    pairs.append((query.strip(), answer.strip()))
                pending_query = None
    if limit is not None:
        pairs = pairs[:limit]
    return pairs
