"""Export Easy Dataset QA records to Alpaca / ShareGPT / plain QA."""

from __future__ import annotations

from typing import Any


MINIMUM_QA_KEYS = (
    "id",
    "doc_id",
    "chunk_id",
    "question",
    "answer",
    "synthesis_mode",
)
OPTIONAL_QA_KEYS = (
    "ga_pair_id",
    "genre_title",
    "audience_title",
    "question_index",
    "cot",
    "cot_source",
)
EXTRA_QA_KEYS = ("model", "generated_at", "chunk_content")


def project_record(
    record: dict[str, Any],
    keys: tuple[str, ...],
    optional: tuple[str, ...],
    extra: tuple[str, ...],
    *,
    include_extra: bool,
) -> dict[str, Any]:
    projected = {key: record[key] for key in keys if key in record}
    for key in optional:
        if key in record:
            projected[key] = record[key]
    if include_extra:
        for key in extra:
            if key in record:
                projected[key] = record[key]
    return projected


def format_assistant_output(record: dict[str, Any]) -> str:
    """Combine optional CoT with the answer for SFT export formats."""
    answer = str(record["answer"])
    cot = record.get("cot")
    if not isinstance(cot, str) or not cot.strip():
        return answer
    return f"<think>\n{cot.strip()}\n</think>\n{answer}"


def to_alpaca(record: dict[str, Any]) -> dict[str, str]:
    return {
        "instruction": str(record["question"]),
        "input": "",
        "output": format_assistant_output(record),
    }


def to_sharegpt(record: dict[str, Any]) -> dict[str, list[dict[str, str]]]:
    return {
        "conversations": [
            {"from": "human", "value": str(record["question"])},
            {"from": "gpt", "value": format_assistant_output(record)},
        ]
    }


def build_qa_record(
    *,
    record_id: str,
    doc_id: str,
    chunk_id: str,
    question: str,
    answer: str,
    synthesis_mode: str,
    question_index: int,
    model: str,
    generated_at: str,
    chunk_content: str,
    ga_pair_id: str | None = None,
    genre_title: str | None = None,
    audience_title: str | None = None,
    cot: str | None = None,
    cot_source: str | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "id": record_id,
        "doc_id": doc_id,
        "chunk_id": chunk_id,
        "question": question,
        "answer": answer,
        "synthesis_mode": synthesis_mode,
        "question_index": question_index,
        "model": model,
        "generated_at": generated_at,
        "chunk_content": chunk_content,
    }
    if ga_pair_id is not None:
        record["ga_pair_id"] = ga_pair_id
    if genre_title is not None:
        record["genre_title"] = genre_title
    if audience_title is not None:
        record["audience_title"] = audience_title
    if cot is not None and cot.strip():
        record["cot"] = cot.strip()
        if cot_source is not None:
            record["cot_source"] = cot_source
    return record
