"""JSON / JSONL / prompt I/O for Synthetic Data RL."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_text_prompt(prompt_path: Path) -> str:
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt template file not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8").strip()


def fill_prompt_template(template: str, **values: str) -> str:
    result = template
    for key, value in values.items():
        result = result.replace("{" + key + "}", value)
    return result


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")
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


def load_task_definition(path: Path) -> dict[str, str]:
    raw = load_json(path)
    required = ("task_name", "task_description", "input_format", "output_format")
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"Task definition missing key(s): {', '.join(missing)}")
    cleaned: dict[str, str] = {}
    for key in required:
        value = raw[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Task definition '{key}' must be a non-empty string")
        cleaned[key] = value.strip()
    return cleaned


def load_demo_examples(path: Path | None) -> list[dict[str, str]]:
    if path is None:
        return []
    if not path.exists():
        raise FileNotFoundError(f"Demo examples JSONL not found: {path}")
    records = load_jsonl(path)
    cleaned: list[dict[str, str]] = []
    for line_no, record in enumerate(records, start=1):
        if "input" not in record or "output" not in record:
            raise ValueError(
                f"Demo line {line_no} of {path} must include 'input' and 'output'"
            )
        inp = record["input"]
        out = record["output"]
        if not isinstance(inp, str) or not inp.strip():
            raise ValueError(f"Demo line {line_no} of {path}: empty 'input'")
        if not isinstance(out, str) or not out.strip():
            raise ValueError(f"Demo line {line_no} of {path}: empty 'output'")
        cleaned.append({"input": inp.strip(), "output": out.strip()})
    return cleaned


def load_passage_corpus(passages_dir: Path) -> list[str]:
    if not passages_dir.exists():
        raise FileNotFoundError(f"Passages directory not found: {passages_dir}")
    texts: list[str] = []
    jsonl_files = sorted(passages_dir.glob("*.jsonl"))
    if not jsonl_files:
        raise ValueError(f"No .jsonl files found in {passages_dir}")
    for path in jsonl_files:
        for line_no, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
            line = line.strip("\r").strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if isinstance(record, dict):
                if "text" in record and isinstance(record["text"], str) and record["text"].strip():
                    texts.append(record["text"].strip())
                else:
                    joined = " ".join(str(v) for v in record.values() if v is not None).strip()
                    if joined:
                        texts.append(joined)
            elif isinstance(record, str) and record.strip():
                texts.append(record.strip())
            else:
                raise ValueError(f"Unsupported passage record on line {line_no} of {path}")
    if not texts:
        raise ValueError(f"No passage texts loaded from {passages_dir}")
    return texts
