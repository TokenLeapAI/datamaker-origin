"""JSONL / prompt I/O for SynthesizRR."""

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


def _require_nonempty_str(record: dict, key: str, *, line_no: int, path: Path) -> str:
    if key not in record:
        raise ValueError(f"Line {line_no} of {path}: missing required field '{key}'")
    value = record[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Line {line_no} of {path}: '{key}' must be a non-empty string"
        )
    return value.strip()


def load_seed_examples(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Seed examples JSONL not found: {path}")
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
        seed_id = _require_nonempty_str(record, "id", line_no=line_no, path=path)
        text = _require_nonempty_str(record, "text", line_no=line_no, path=path)
        label = _require_nonempty_str(record, "label", line_no=line_no, path=path)
        if seed_id in seen_ids:
            raise ValueError(f"Duplicate seed id '{seed_id}' on line {line_no} of {path}")
        seen_ids.add(seed_id)
        records.append({"id": seed_id, "text": text, "label": label})
    if not records:
        raise ValueError(f"No seed records found in {path}")
    return records


def load_corpus_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Corpus JSONL not found: {path}")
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
        doc_id = _require_nonempty_str(record, "id", line_no=line_no, path=path)
        text = _require_nonempty_str(record, "text", line_no=line_no, path=path)
        if doc_id in seen_ids:
            raise ValueError(f"Duplicate corpus id '{doc_id}' on line {line_no} of {path}")
        seen_ids.add(doc_id)
        records.append({"id": doc_id, "text": text})
    if not records:
        raise ValueError(f"No corpus records found in {path}")
    return records


def load_done_synth_keys(path: Path) -> set[tuple[str, str]]:
    """Resume keys: (seed_id, corpus_id)."""
    done: set[tuple[str, str]] = set()
    for record in load_jsonl_records(path):
        seed_id = record.get("seed_id")
        corpus_id = record.get("corpus_id")
        if isinstance(seed_id, str) and isinstance(corpus_id, str):
            done.add((seed_id, corpus_id))
    return done
