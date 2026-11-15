"""JSONL / prompt I/O for WebR synthesis."""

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


def validate_web_record(record: dict, *, line_no: int, path: Path) -> dict:
    if "webpage" not in record:
        raise ValueError(f"Line {line_no} of {path}: document must include 'webpage'")
    webpage = record["webpage"]
    if not isinstance(webpage, str) or not webpage.strip():
        raise ValueError(
            f"Line {line_no} of {path}: 'webpage' must be a non-empty string"
        )
    cleaned = dict(record)
    cleaned["webpage"] = webpage.strip()
    doc_id = cleaned.get("id")
    if doc_id is None:
        cleaned["id"] = f"web_{line_no}"
    elif not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError(
            f"Line {line_no} of {path}: optional 'id' must be a non-empty string"
        )
    else:
        cleaned["id"] = doc_id.strip()
    domain = cleaned.get("domain")
    if domain is not None:
        if not isinstance(domain, str) or not domain.strip():
            raise ValueError(
                f"Line {line_no} of {path}: optional 'domain' must be a non-empty string"
            )
        cleaned["domain"] = domain.strip()
    return cleaned


def load_web_docs_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Web docs JSONL file not found: {path}")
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
        record = validate_web_record(record, line_no=line_no, path=path)
        if record["id"] in seen_ids:
            raise ValueError(f"Duplicate id '{record['id']}' on line {line_no} of {path}")
        seen_ids.add(record["id"])
        records.append(record)
    if not records:
        raise ValueError(f"No web document records found in {path}")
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


def load_done_prompt_ids(path: Path) -> set[str]:
    done: set[str] = set()
    for line_no, record in enumerate(load_jsonl_records(path), start=1):
        value = record.get("prompt_id")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Existing line {line_no} of {path} must include non-empty 'prompt_id'"
            )
        done.add(value.strip())
    return done


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
