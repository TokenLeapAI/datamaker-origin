"""JSONL / prompt I/O for Synthetic Mixed Training (no project-external deps)."""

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


def _optional_str(record: dict, key: str) -> str:
    value = record.get(key, "")
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"Field '{key}' must be a string when present")
    return value.strip()


def validate_source_record(record: dict, *, line_no: int, path: Path) -> dict:
    if "id" not in record:
        raise ValueError(f"Line {line_no} of {path}: source record must include 'id'")
    if "text" not in record:
        raise ValueError(f"Line {line_no} of {path}: source record must include 'text'")
    doc_id = record["id"]
    text = record["text"]
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError(f"Line {line_no} of {path}: 'id' must be a non-empty string")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Line {line_no} of {path}: 'text' must be a non-empty string")
    cleaned = dict(record)
    cleaned["id"] = doc_id.strip()
    cleaned["text"] = text.strip()
    cleaned["doc_name"] = _optional_str(record, "doc_name") or cleaned["id"]
    cleaned["company"] = _optional_str(record, "company")
    cleaned["author"] = _optional_str(record, "author")
    return cleaned


def validate_replay_record(record: dict, *, line_no: int, path: Path) -> dict:
    if "id" not in record:
        raise ValueError(f"Line {line_no} of {path}: replay record must include 'id'")
    if "text" not in record:
        raise ValueError(f"Line {line_no} of {path}: replay record must include 'text'")
    doc_id = record["id"]
    text = record["text"]
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError(f"Line {line_no} of {path}: 'id' must be a non-empty string")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Line {line_no} of {path}: 'text' must be a non-empty string")
    cleaned = dict(record)
    cleaned["id"] = doc_id.strip()
    cleaned["text"] = text.strip()
    return cleaned


def load_source_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Source JSONL file not found: {path}")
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
        record = validate_source_record(record, line_no=line_no, path=path)
        if record["id"] in seen_ids:
            raise ValueError(f"Duplicate id '{record['id']}' on line {line_no} of {path}")
        seen_ids.add(record["id"])
        records.append(record)
    if not records:
        raise ValueError(f"No source records found in {path}")
    return records


def load_replay_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Replay JSONL file not found: {path}")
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
        record = validate_replay_record(record, line_no=line_no, path=path)
        if record["id"] in seen_ids:
            raise ValueError(f"Duplicate id '{record['id']}' on line {line_no} of {path}")
        seen_ids.add(record["id"])
        records.append(record)
    if not records:
        raise ValueError(f"No replay records found in {path}")
    return records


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


def load_done_keys(path: Path, *, key_fields: tuple[str, ...]) -> set[tuple]:
    done: set[tuple] = set()
    for line_no, record in enumerate(load_jsonl_records(path), start=1):
        values: list[object] = []
        for field in key_fields:
            value = record.get(field)
            if field.endswith("_index") or field == "pair_index" or field == "strategy_index":
                if not isinstance(value, int) or isinstance(value, bool):
                    raise ValueError(
                        f"Existing output line {line_no} of {path} must include int '{field}'"
                    )
            else:
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(
                        f"Existing output line {line_no} of {path} must include "
                        f"non-empty '{field}'"
                    )
                value = value.strip()
            values.append(value)
        done.add(tuple(values))
    return done


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def preview_text(text: str, *, max_len: int = 60) -> str:
    stripped = text.strip()
    if len(stripped) <= max_len:
        return stripped
    return stripped[:max_len] + "..."
