"""Questioner / Responder prompt helpers and response parsing."""

from __future__ import annotations

import re
from dataclasses import dataclass

from lib.cluster import ClusterDoc
from lib.io_utils import fill_prompt_template

DOC_TAG_RE = re.compile(r"\[?\s*(\d+)\s*\]\s*(.+)", re.DOTALL)
THINK_SPLIT = "\n</think>\n\n"


@dataclass(frozen=True)
class ParsedQuery:
    local_doc_id: int
    query: str


def strip_citation_brackets(text: str) -> str:
    return re.sub(r"\[\d+\]", "", text)


def format_documents(docs: list[ClusterDoc]) -> str:
    parts: list[str] = []
    for i, doc in enumerate(docs, start=1):
        cleaned = strip_citation_brackets(doc.text).strip()
        parts.append(f"[{i}] {cleaned}")
    return "\n---\n".join(parts)


def format_history(messages: list[dict]) -> str:
    lines: list[str] = []
    for message in messages:
        role = "User" if message["role"] == "user" else "Assistant"
        lines.append(f"{role}: {message['content']}")
    return "\n".join(lines)


def format_previous_questions(messages: list[dict]) -> str:
    questions = [m["content"] for m in messages if m.get("role") == "user"]
    if not questions:
        return "(None)"
    return "\n".join(f"{i}. {q}" for i, q in enumerate(questions, start=1))


def build_query_prompt(
    template: str,
    *,
    documents: list[ClusterDoc],
    messages: list[dict] | None,
) -> str:
    docs_str = format_documents(documents)
    if not messages:
        return fill_prompt_template(template, DOCUMENTS=docs_str)
    return fill_prompt_template(
        template,
        DOCUMENTS=docs_str,
        HISTORY=format_history(messages),
        PREVIOUS_QUESTIONS=format_previous_questions(messages),
    )


def build_response_prompt(
    template: str,
    *,
    gold_doc: ClusterDoc,
    question: str,
) -> str:
    cleaned = strip_citation_brackets(gold_doc.text).strip()
    return fill_prompt_template(template, DOCUMENTS=cleaned, QUESTION=question)


def _strip_think(text: str) -> str:
    if THINK_SPLIT in text:
        return text.split(THINK_SPLIT)[-1].strip()
    return text.strip()


def parse_query_response(raw: str) -> ParsedQuery | None:
    """Extract `[N] question` from Questioner output."""
    text = _strip_think(raw)
    if not text:
        return None
    # Prefer an explicit **Question:** block when present.
    if "**Question:**" in text:
        text = text.split("**Question:**")[-1].strip()
    match = DOC_TAG_RE.search(text)
    if not match:
        return None
    local_id = int(match.group(1))
    query = match.group(2).strip()
    query = query.split("\n")[0].strip()
    if not query or local_id < 1:
        return None
    return ParsedQuery(local_doc_id=local_id, query=query)


def parse_response_text(raw: str) -> str:
    text = _strip_think(raw)
    return text.strip()


def preview_text(text: str, *, max_len: int = 60) -> str:
    stripped = text.strip()
    if len(stripped) <= max_len:
        return stripped
    return stripped[:max_len] + "..."
