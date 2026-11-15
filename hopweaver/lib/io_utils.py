"""JSONL / prompt I/O for HopWeaver (no project-external deps)."""

from __future__ import annotations

import json
from pathlib import Path


def load_text_prompt(prompt_path: Path) -> str:
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt template file not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8").strip()


def fill_prompt_template(template: str, **values: str) -> str:
    result = template
    for key, value in values.items():
        result = result.replace("{" + key + "}", value)
    return result


def preview_text(text: str, *, max_len: int = 60) -> str:
    stripped = text.strip()
    if len(stripped) <= max_len:
        return stripped
    return stripped[:max_len] + "..."


def validate_document_record(record: dict) -> dict:
    for key in ("id", "title", "contents"):
        if key not in record:
            raise ValueError(f"Document record must include '{key}'")
    doc_id = record["id"]
    title = record["title"]
    contents = record["contents"]
    if isinstance(doc_id, bool) or not isinstance(doc_id, (str, int)):
        raise ValueError("Document record 'id' must be a non-empty string or int")
    doc_id_s = str(doc_id).strip()
    if not doc_id_s:
        raise ValueError("Document record 'id' must be a non-empty string or int")
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Document record 'title' must be a non-empty string")
    if not isinstance(contents, str) or not contents.strip():
        raise ValueError("Document record 'contents' must be a non-empty string")
    cleaned = dict(record)
    cleaned["id"] = doc_id_s
    cleaned["title"] = title.strip()
    cleaned["contents"] = contents.strip()
    return cleaned


def load_corpus_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Corpus JSONL file not found: {path}")
    records: list[dict] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip("\r").strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_no} of {path}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object on line {line_no} of {path}")
            try:
                record = validate_document_record(record)
            except ValueError as exc:
                raise ValueError(f"Line {line_no} of {path}: {exc}") from exc
            if record["id"] in seen_ids:
                raise ValueError(
                    f"Duplicate document id '{record['id']}' on line {line_no}"
                )
            seen_ids.add(record["id"])
            records.append(record)
    if not records:
        raise ValueError(f"No document records found in {path}")
    return records


def load_done_keys(path: Path, *, question_type: str) -> set[str]:
    """Return resume keys already present for a question type."""
    if not path.exists():
        return set()
    done: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        line = line.strip("\r").strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
        if not isinstance(record, dict):
            raise ValueError(f"Expected JSON object on line {line_no} of {path}")
        qtype = record.get("question_type")
        if qtype != question_type:
            raise ValueError(
                f"Existing output line {line_no} of {path} has question_type "
                f"{qtype!r}, expected {question_type!r}"
            )
        key = record.get("resume_key")
        if not isinstance(key, str) or not key.strip():
            raise ValueError(
                f"Existing output line {line_no} of {path} must include "
                f"non-empty 'resume_key'"
            )
        done.add(key.strip())
    return done


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()
