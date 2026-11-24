"""JSONL / prompt I/O for DataArc (stdlib only beyond callers)."""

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


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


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


def validate_document_record(record: dict, *, line_no: int, path: Path) -> dict:
    if "id" not in record:
        raise ValueError(f"Line {line_no} of {path}: document must include 'id'")
    if "text" not in record:
        raise ValueError(f"Line {line_no} of {path}: document must include 'text'")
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


def load_documents_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Documents JSONL file not found: {path}")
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
        record = validate_document_record(record, line_no=line_no, path=path)
        if record["id"] in seen_ids:
            raise ValueError(f"Duplicate id '{record['id']}' on line {line_no} of {path}")
        seen_ids.add(record["id"])
        records.append(record)
    if not records:
        raise ValueError(f"No document records found in {path}")
    return records


def load_demo_examples(path: Path | None) -> list[dict]:
    if path is None:
        return []
    if not path.exists():
        raise FileNotFoundError(f"Demo examples file not found: {path}")
    records = load_jsonl_records(path)
    demos: list[dict] = []
    for idx, record in enumerate(records, start=1):
        if "input" not in record or "output" not in record:
            raise ValueError(f"Demo example {idx} in {path} must include 'input' and 'output'")
        inp = record["input"]
        out = record["output"]
        if not isinstance(inp, str) or not inp.strip():
            raise ValueError(f"Demo example {idx} in {path}: 'input' must be non-empty string")
        if not isinstance(out, str) or not out.strip():
            raise ValueError(f"Demo example {idx} in {path}: 'output' must be non-empty string")
        demos.append({"input": inp.strip(), "output": out.strip()})
    return demos
