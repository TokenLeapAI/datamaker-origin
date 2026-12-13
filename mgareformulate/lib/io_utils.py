"""JSONL and prompt I/O for MGA reformulation."""

from __future__ import annotations

import json
import re
from pathlib import Path

_PLACEHOLDER = re.compile(r"\{([a-zA-Z0-9_]+)\}")


def load_text_prompt(prompt_path: Path) -> str:
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt template file not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8").strip()


def fill_prompt_template(template: str, **values: str) -> str:
    """Replace ``{key}`` placeholders in one pass so values are not re-scanned."""

    def replacer(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in values:
            return values[key]
        return match.group(0)

    return _PLACEHOLDER.sub(replacer, template)


def load_documents(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Documents JSONL file not found: {path}")
    if path.suffix.lower() != ".jsonl":
        raise ValueError(f"Expected a .jsonl file, got: {path}")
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
        cleaned = _validate_document(record, line_no=line_no, path=path)
        if cleaned["id"] in seen_ids:
            raise ValueError(f"Duplicate id '{cleaned['id']}' on line {line_no} of {path}")
        seen_ids.add(cleaned["id"])
        records.append(cleaned)
    if not records:
        raise ValueError(f"No document records found in {path}")
    return records


def _validate_document(record: dict, *, line_no: int, path: Path) -> dict:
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
    source = record.get("source", "unknown")
    if source is None:
        source = "unknown"
    if not isinstance(source, str) or not source.strip():
        raise ValueError(
            f"Line {line_no} of {path}: 'source' must be a non-empty string when present"
        )
    return {"id": doc_id.strip(), "text": text.strip(), "source": source.strip()}


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
