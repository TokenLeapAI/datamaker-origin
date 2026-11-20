"""JSONL / prompt I/O for Easy Dataset (stdlib only beyond callers)."""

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


EVAL_QUESTION_TYPES = ("short_answer", "open_ended")


def validate_eval_question_record(
    record: dict,
    *,
    line_no: int,
    path: Path,
    require_model_answer: bool,
) -> dict:
    if "id" not in record:
        raise ValueError(f"Line {line_no} of {path}: eval item must include 'id'")
    if "question" not in record:
        raise ValueError(f"Line {line_no} of {path}: eval item must include 'question'")
    if "reference_answer" not in record:
        raise ValueError(
            f"Line {line_no} of {path}: eval item must include 'reference_answer'"
        )

    item_id = record["id"]
    question = record["question"]
    reference = record["reference_answer"]
    if not isinstance(item_id, str) or not item_id.strip():
        raise ValueError(f"Line {line_no} of {path}: 'id' must be a non-empty string")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(
            f"Line {line_no} of {path}: 'question' must be a non-empty string"
        )
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError(
            f"Line {line_no} of {path}: 'reference_answer' must be a non-empty string"
        )

    qtype = record.get("question_type", "open_ended")
    if not isinstance(qtype, str) or not qtype.strip():
        raise ValueError(
            f"Line {line_no} of {path}: 'question_type' must be a non-empty string"
        )
    qtype = qtype.strip().lower()
    if qtype not in EVAL_QUESTION_TYPES:
        raise ValueError(
            f"Line {line_no} of {path}: 'question_type' must be one of "
            f"{EVAL_QUESTION_TYPES}"
        )

    cleaned = dict(record)
    cleaned["id"] = item_id.strip()
    cleaned["question"] = question.strip()
    cleaned["reference_answer"] = reference.strip()
    cleaned["question_type"] = qtype

    model_answer = cleaned.get("model_answer")
    if model_answer is None or (
        isinstance(model_answer, str) and not model_answer.strip()
    ):
        if require_model_answer:
            raise ValueError(
                f"Line {line_no} of {path}: 'model_answer' is required for judge_only mode"
            )
        cleaned.pop("model_answer", None)
    else:
        if not isinstance(model_answer, str):
            raise ValueError(
                f"Line {line_no} of {path}: 'model_answer' must be a string when present"
            )
        cleaned["model_answer"] = model_answer.strip()
    return cleaned


def load_eval_questions_jsonl(
    path: Path,
    *,
    require_model_answer: bool,
) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Eval questions JSONL file not found: {path}")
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
        record = validate_eval_question_record(
            record,
            line_no=line_no,
            path=path,
            require_model_answer=require_model_answer,
        )
        if record["id"] in seen_ids:
            raise ValueError(f"Duplicate id '{record['id']}' on line {line_no} of {path}")
        seen_ids.add(record["id"])
        records.append(record)
    if not records:
        raise ValueError(f"No eval question records found in {path}")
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


def load_done_ids(path: Path) -> set[str]:
    """Return record ``id`` values already present in a JSONL."""
    done: set[str] = set()
    for line_no, record in enumerate(load_jsonl_records(path), start=1):
        record_id = record.get("id")
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(
                f"Existing record line {line_no} of {path} must include non-empty 'id'"
            )
        done.add(record_id.strip())
    return done


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
