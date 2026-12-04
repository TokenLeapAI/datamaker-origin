"""Gorilla API Zoo / API Store loader (``doctype=api``)."""

from __future__ import annotations

import json
from pathlib import Path

from lib.chunk import Chunk

API_REQUIRED_FIELDS = (
    "user_name",
    "api_name",
    "api_call",
    "api_version",
    "api_arguments",
    "functionality",
)


def validate_api_record(record: dict, *, index: int, path: Path) -> dict:
    if not isinstance(record, dict):
        raise ValueError(f"API entry {index} of {path} must be a JSON object")
    missing = [field for field in API_REQUIRED_FIELDS if field not in record]
    if missing:
        raise TypeError(
            "API documentation is not in the format specified by the Gorilla API Store: "
            f"Missing field(s) {missing} in entry {index} of {path}"
        )
    api_name = record.get("api_name")
    if not isinstance(api_name, str) or not api_name.strip():
        raise ValueError(f"API entry {index} of {path}: 'api_name' must be a non-empty string")
    return record


def load_api_zoo(path: Path) -> list[dict]:
    """Load a Gorilla API Store JSON array into ``{id, text}`` documents.

    Each API object becomes one document; ``text`` is ``str(api_object)`` as in
    upstream ``raft.py`` ``get_chunks`` for ``doctype=api``.
    """
    if not path.exists():
        raise FileNotFoundError(f"API Zoo JSON file not found: {path}")
    if path.is_dir():
        raise ValueError(f"API Zoo path must be a JSON file, not a directory: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, list):
        raise ValueError(f"API Zoo file must be a JSON array: {path}")
    if not payload:
        raise ValueError(f"No API entries found in {path}")

    documents: list[dict] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(payload):
        record = validate_api_record(raw, index=index, path=path)
        doc_id = str(record["api_name"]).strip()
        if doc_id in seen_ids:
            raise ValueError(f"Duplicate api_name '{doc_id}' in {path} (entry {index})")
        seen_ids.add(doc_id)
        documents.append(
            {
                "id": doc_id,
                "text": str(record),
            }
        )
    return documents


def chunk_api_documents(documents: list[dict]) -> list[Chunk]:
    """One chunk per API document (upstream does not SemanticChunk API entries)."""
    chunks: list[Chunk] = []
    for doc in documents:
        text = str(doc["text"]).strip()
        if not text:
            continue
        chunks.append(
            Chunk(
                chunk_id=len(chunks),
                text=text,
                source_doc_id=str(doc["id"]),
            )
        )
    return chunks
