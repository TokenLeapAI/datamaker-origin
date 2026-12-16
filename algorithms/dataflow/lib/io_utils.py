"""JSONL / prompt I/O for DataFlow quick-run pipelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable


def load_text_prompt(prompt_path: Path) -> str:
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt template file not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8").strip()


def fill_prompt_template(template: str, **values: str) -> str:
    result = template
    for key, value in values.items():
        result = result.replace("{" + key + "}", value)
    return result


def load_jsonl_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records: list[dict] = []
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
        records.append(record)
    return records


def load_done_ids(path: Path) -> set[str]:
    done: set[str] = set()
    for line_no, record in enumerate(load_jsonl_records(path), start=1):
        record_id = record.get("id")
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(
                f"Existing record line {line_no} of {path} must include non-empty 'id'"
            )
        done.add(record_id.strip())
    return done


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def _require_nonempty_str(record: dict, key: str, *, line_no: int, path: Path) -> str:
    if key not in record:
        raise ValueError(f"Line {line_no} of {path}: must include '{key}'")
    value = record[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Line {line_no} of {path}: '{key}' must be a non-empty string")
    return value.strip()


def _load_validated_jsonl(
    path: Path,
    validate: Callable[[dict, int, Path], dict],
) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")
    records: list[dict] = []
    seen_ids: set[str] = set()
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
        cleaned = validate(record, line_no, path)
        rid = cleaned["id"]
        if rid in seen_ids:
            raise ValueError(f"Duplicate id '{rid}' on line {line_no} of {path}")
        seen_ids.add(rid)
        records.append(cleaned)
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def validate_document_record(record: dict, line_no: int, path: Path) -> dict:
    doc_id = _require_nonempty_str(record, "id", line_no=line_no, path=path)
    text = _require_nonempty_str(record, "text", line_no=line_no, path=path)
    cleaned = dict(record)
    cleaned["id"] = doc_id
    cleaned["text"] = text
    return cleaned


def load_documents_jsonl(path: Path) -> list[dict]:
    return _load_validated_jsonl(path, validate_document_record)


def validate_corpus_record(record: dict, line_no: int, path: Path) -> dict:
    doc_id = _require_nonempty_str(record, "id", line_no=line_no, path=path)
    raw = _require_nonempty_str(record, "raw_content", line_no=line_no, path=path)
    cleaned = dict(record)
    cleaned["id"] = doc_id
    cleaned["raw_content"] = raw
    return cleaned


def load_corpus_jsonl(path: Path) -> list[dict]:
    return _load_validated_jsonl(path, validate_corpus_record)


def validate_math_qa_record(record: dict, line_no: int, path: Path) -> dict:
    item_id = _require_nonempty_str(record, "id", line_no=line_no, path=path)
    instruction = _require_nonempty_str(record, "instruction", line_no=line_no, path=path)
    cleaned = dict(record)
    cleaned["id"] = item_id
    cleaned["instruction"] = instruction
    golden = record.get("golden_answer")
    if golden is not None:
        if not isinstance(golden, str):
            raise ValueError(f"Line {line_no} of {path}: 'golden_answer' must be a string")
        cleaned["golden_answer"] = golden.strip()
    source = record.get("source")
    if source is not None:
        if not isinstance(source, str):
            raise ValueError(f"Line {line_no} of {path}: 'source' must be a string")
        cleaned["source"] = source.strip()
    return cleaned


def load_math_qa_jsonl(path: Path) -> list[dict]:
    return _load_validated_jsonl(path, validate_math_qa_record)


def validate_text2sql_record(record: dict, line_no: int, path: Path) -> dict:
    item_id = _require_nonempty_str(record, "id", line_no=line_no, path=path)
    schema = _require_nonempty_str(record, "schema", line_no=line_no, path=path)
    question = _require_nonempty_str(record, "question", line_no=line_no, path=path)
    sql = record.get("SQL", record.get("sql"))
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError(f"Line {line_no} of {path}: must include non-empty 'SQL'")
    cleaned = dict(record)
    cleaned["id"] = item_id
    cleaned["schema"] = schema
    cleaned["question"] = question
    cleaned["SQL"] = sql.strip()
    db_id = record.get("db_id")
    if db_id is not None:
        if not isinstance(db_id, str) or not db_id.strip():
            raise ValueError(f"Line {line_no} of {path}: 'db_id' must be a non-empty string")
        cleaned["db_id"] = db_id.strip()
    evidence = record.get("evidence", "")
    if evidence is None:
        evidence = ""
    if not isinstance(evidence, str):
        raise ValueError(f"Line {line_no} of {path}: 'evidence' must be a string")
    cleaned["evidence"] = evidence.strip()
    return cleaned


def load_text2sql_jsonl(path: Path) -> list[dict]:
    return _load_validated_jsonl(path, validate_text2sql_record)


def validate_rag_doc_record(record: dict, line_no: int, path: Path) -> dict:
    doc_id = _require_nonempty_str(record, "id", line_no=line_no, path=path)
    contents = _require_nonempty_str(record, "contents", line_no=line_no, path=path)
    cleaned = dict(record)
    cleaned["id"] = doc_id
    cleaned["contents"] = contents
    return cleaned


def load_rag_docs_jsonl(path: Path) -> list[dict]:
    return _load_validated_jsonl(path, validate_rag_doc_record)


def validate_sft_input_record(record: dict, line_no: int, path: Path) -> dict:
    item_id = _require_nonempty_str(record, "id", line_no=line_no, path=path)
    instruction = _require_nonempty_str(record, "instruction", line_no=line_no, path=path)
    output = _require_nonempty_str(record, "output", line_no=line_no, path=path)
    cleaned = dict(record)
    cleaned["id"] = item_id
    cleaned["instruction"] = instruction
    cleaned["output"] = output
    return cleaned


def load_sft_input_jsonl(path: Path) -> list[dict]:
    return _load_validated_jsonl(path, validate_sft_input_record)


def project_record(
    record: dict[str, Any],
    minimum_keys: tuple[str, ...],
    extra_keys: tuple[str, ...] = (),
    *,
    include_extra: bool,
) -> dict[str, Any]:
    projected = {key: record[key] for key in minimum_keys if key in record}
    if include_extra:
        for key in extra_keys:
            if key in record:
                projected[key] = record[key]
    return projected
