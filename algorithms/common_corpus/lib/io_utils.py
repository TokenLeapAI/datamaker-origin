"""JSONL and prompt I/O for Common Corpus curation."""

from __future__ import annotations

import json
from pathlib import Path

from lib.config import COLLECTIONS

REQUIRED_SEED_KEYS = ("id", "text", "collection", "license", "language")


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


def validate_seed_record(record: dict, *, line_no: int, path: Path) -> dict:
    for key in REQUIRED_SEED_KEYS:
        if key not in record:
            raise ValueError(f"Line {line_no} of {path}: seed must include '{key}'")
    doc_id = record["id"]
    text = record["text"]
    collection = record["collection"]
    license_name = record["license"]
    language = record["language"]
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError(f"Line {line_no} of {path}: 'id' must be a non-empty string")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Line {line_no} of {path}: 'text' must be a non-empty string")
    if not isinstance(collection, str) or collection.strip() not in COLLECTIONS:
        raise ValueError(
            f"Line {line_no} of {path}: 'collection' must be one of {COLLECTIONS}"
        )
    if not isinstance(license_name, str) or not license_name.strip():
        raise ValueError(f"Line {line_no} of {path}: 'license' must be a non-empty string")
    if not isinstance(language, str) or not language.strip():
        raise ValueError(f"Line {line_no} of {path}: 'language' must be a non-empty string")

    cleaned = dict(record)
    cleaned["id"] = doc_id.strip()
    cleaned["text"] = text.strip()
    cleaned["collection"] = collection.strip()
    cleaned["license"] = license_name.strip()
    cleaned["language"] = language.strip()
    return cleaned


def load_seeds_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Seed JSONL file not found: {path}")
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
        record = validate_seed_record(record, line_no=line_no, path=path)
        if record["id"] in seen_ids:
            raise ValueError(f"Duplicate id '{record['id']}' on line {line_no} of {path}")
        seen_ids.add(record["id"])
        records.append(record)
    if not records:
        raise ValueError(f"No seed records found in {path}")
    return records


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
