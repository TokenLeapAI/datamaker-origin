"""JSONL / prompt I/O for GainRAG gain-signal synthesis."""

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


def _require_nonempty_str(record: dict[str, Any], key: str, *, line_no: int, path: Path) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Line {line_no} of {path}: '{key}' must be a non-empty string"
        )
    return value.strip()


def validate_qa_record(record: dict[str, Any], *, line_no: int, path: Path) -> dict[str, Any]:
    question = _require_nonempty_str(record, "question", line_no=line_no, path=path)
    answers = record.get("answers")
    if not isinstance(answers, list) or not answers:
        raise ValueError(
            f"Line {line_no} of {path}: 'answers' must be a non-empty list"
        )
    cleaned_answers: list[str] = []
    for i, answer in enumerate(answers):
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(
                f"Line {line_no} of {path}: answers[{i}] must be a non-empty string"
            )
        cleaned_answers.append(answer.strip())

    ctxs = record.get("ctxs")
    if not isinstance(ctxs, list) or not ctxs:
        raise ValueError(f"Line {line_no} of {path}: 'ctxs' must be a non-empty list")
    cleaned_ctxs: list[dict[str, Any]] = []
    for i, ctx in enumerate(ctxs):
        if not isinstance(ctx, dict):
            raise ValueError(
                f"Line {line_no} of {path}: ctxs[{i}] must be an object"
            )
        title = ctx.get("title", "")
        text = ctx.get("text")
        if not isinstance(title, str):
            raise ValueError(
                f"Line {line_no} of {path}: ctxs[{i}].title must be a string"
            )
        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Line {line_no} of {path}: ctxs[{i}].text must be a non-empty string"
            )
        cleaned = {
            "title": title.strip(),
            "text": text.strip(),
        }
        if "hasanswer" in ctx:
            cleaned["hasanswer"] = bool(ctx["hasanswer"])
        if "score" in ctx:
            cleaned["score"] = ctx["score"]
        cleaned_ctxs.append(cleaned)

    out: dict[str, Any] = {
        "question": question,
        "answers": cleaned_answers,
        "ctxs": cleaned_ctxs,
    }
    record_id = record.get("id")
    if record_id is None:
        out["id"] = f"qa_{line_no}"
    elif not isinstance(record_id, str) or not record_id.strip():
        raise ValueError(
            f"Line {line_no} of {path}: optional 'id' must be a non-empty string"
        )
    else:
        out["id"] = record_id.strip()
    return out


def load_qa_retrieved_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"QA retrieved JSONL file not found: {path}")
    records: list[dict[str, Any]] = []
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
        record = validate_qa_record(record, line_no=line_no, path=path)
        if record["id"] in seen_ids:
            raise ValueError(f"Duplicate id '{record['id']}' on line {line_no} of {path}")
        seen_ids.add(record["id"])
        records.append(record)
    if not records:
        raise ValueError(f"No QA records found in {path}")
    return records


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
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


def load_done_queries(path: Path) -> set[str]:
    done: set[str] = set()
    for line_no, record in enumerate(load_jsonl_records(path), start=1):
        value = record.get("query")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Existing line {line_no} of {path} must include non-empty 'query'"
            )
        done.add(value.strip())
    return done


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
