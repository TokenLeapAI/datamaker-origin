"""JSONL / prompt I/O for generative-retrieval synthesis."""

from __future__ import annotations

import json
from pathlib import Path

METADATA_FIELDS = ("title", "author", "source", "category", "publish_time")


def load_text_prompt(prompt_path: Path) -> str:
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt template file not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8").strip()


def fill_prompt_template(template: str, **values: str) -> str:
    result = template
    for key, value in values.items():
        result = result.replace("{" + key + "}", value)
    return result


def validate_corpus_record(record: dict, *, line_no: int, path: Path) -> dict:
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
    for field in METADATA_FIELDS:
        if field in cleaned and cleaned[field] is not None:
            value = cleaned[field]
            if not isinstance(value, str):
                raise ValueError(
                    f"Line {line_no} of {path}: optional '{field}' must be a string"
                )
            cleaned[field] = value.strip()
    return cleaned


def load_corpus_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Corpus JSONL file not found: {path}")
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
        record = validate_corpus_record(record, line_no=line_no, path=path)
        if record["id"] in seen_ids:
            raise ValueError(f"Duplicate id '{record['id']}' on line {line_no} of {path}")
        seen_ids.add(record["id"])
        records.append(record)
    if not records:
        raise ValueError(f"No document records found in {path}")
    return records


def format_metadata(doc: dict) -> str:
    lines: list[str] = []
    for field in METADATA_FIELDS:
        value = doc.get(field)
        if isinstance(value, str) and value.strip():
            lines.append(f"{field}: {value.strip()}")
    if not lines:
        return "(no metadata)"
    return "\n".join(lines)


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


def load_done_chunk_ids(path: Path, *, id_field: str = "chunk_id") -> set[str]:
    done: set[str] = set()
    for line_no, record in enumerate(load_jsonl_records(path), start=1):
        value = record.get(id_field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Existing line {line_no} of {path} must include non-empty '{id_field}'"
            )
        done.add(value.strip())
    return done


def load_done_sft_keys(path: Path) -> set[int]:
    """Resume key: interleaved ``row_index`` (keeps Context2ID upsamples)."""
    done: set[int] = set()
    for line_no, record in enumerate(load_jsonl_records(path), start=1):
        row_index = record.get("row_index")
        if not isinstance(row_index, int) or isinstance(row_index, bool):
            raise ValueError(
                f"Existing SFT line {line_no} of {path} must include int 'row_index'"
            )
        done.add(row_index)
    return done


def load_done_preference_keys(path: Path) -> set[tuple[str, str, str]]:
    """Resume key: (query, positive_id, negative_id)."""
    done: set[tuple[str, str, str]] = set()
    for line_no, record in enumerate(load_jsonl_records(path), start=1):
        query = record.get("query")
        positive_id = record.get("positive_id")
        negative_id = record.get("negative_id")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                f"Existing preference line {line_no} of {path} must include 'query'"
            )
        if not isinstance(positive_id, str) or not positive_id.strip():
            raise ValueError(
                f"Existing preference line {line_no} of {path} must include 'positive_id'"
            )
        if not isinstance(negative_id, str) or not negative_id.strip():
            raise ValueError(
                f"Existing preference line {line_no} of {path} must include 'negative_id'"
            )
        done.add((query.strip(), positive_id.strip(), negative_id.strip()))
    return done


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
