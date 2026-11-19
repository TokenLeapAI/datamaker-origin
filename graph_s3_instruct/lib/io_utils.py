"""JSONL / prompt I/O for Graph-S3 instruct synthesis."""

from __future__ import annotations

import json
from pathlib import Path

from lib.graph import Triple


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


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def load_graph_triples(path: Path) -> list[Triple]:
    if not path.exists():
        raise FileNotFoundError(f"Graph JSONL file not found: {path}")
    triples: list[Triple] = []
    seen: set[str] = set()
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
        for key in ("head", "relation", "tail"):
            if key not in record:
                raise ValueError(f"Line {line_no} of {path}: triple must include '{key}'")
            if not isinstance(record[key], str) or not record[key].strip():
                raise ValueError(
                    f"Line {line_no} of {path}: '{key}' must be a non-empty string"
                )
        triple = Triple(
            head=record["head"].strip(),
            relation=record["relation"].strip(),
            tail=record["tail"].strip(),
        )
        key = triple.format()
        if key in seen:
            continue
        seen.add(key)
        triples.append(triple)
    if not triples:
        raise ValueError(f"No triples found in {path}")
    return triples


def _require_str_list(record: dict, key: str, *, line_no: int, path: Path) -> list[str]:
    value = record.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError(f"Line {line_no} of {path}: '{key}' must be a non-empty list")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"Line {line_no} of {path}: each '{key}' entry must be a non-empty string"
            )
        out.append(item.strip())
    return out


def load_qa_seeds(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"QA seed JSONL file not found: {path}")
    seeds: list[dict] = []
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
        for key in ("id", "question"):
            if key not in record or not isinstance(record[key], str) or not record[key].strip():
                raise ValueError(
                    f"Line {line_no} of {path}: '{key}' must be a non-empty string"
                )
        seed_id = record["id"].strip()
        if seed_id in seen_ids:
            raise ValueError(f"Duplicate id '{seed_id}' on line {line_no} of {path}")
        seen_ids.add(seed_id)
        answers = _require_str_list(record, "answers", line_no=line_no, path=path)
        entities = _require_str_list(
            record, "question_entities", line_no=line_no, path=path
        )
        seeds.append(
            {
                "id": seed_id,
                "question": record["question"].strip(),
                "answers": answers,
                "question_entities": entities,
            }
        )
    if not seeds:
        raise ValueError(f"No QA seeds found in {path}")
    return seeds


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
