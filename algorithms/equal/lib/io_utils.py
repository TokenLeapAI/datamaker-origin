"""JSONL and prompt I/O for EQUAL."""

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
    def replacer(match: re.Match[str]) -> str:
        key = match.group(1)
        if key in values:
            return values[key]
        return match.group(0)

    return _PLACEHOLDER.sub(replacer, template)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()


def _load_jsonl(path: Path) -> list[dict]:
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
    if not records:
        raise ValueError(f"No records found in {path}")
    return records


def load_documents(path: Path) -> list[dict]:
    records = _load_jsonl(path)
    seen: set[str] = set()
    out: list[dict] = []
    for i, record in enumerate(records, start=1):
        doc_id = record.get("id")
        text = record.get("text")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError(f"Line {i} of {path}: missing id")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Line {i} of {path}: missing text")
        if doc_id in seen:
            raise ValueError(f"Duplicate document id {doc_id}")
        seen.add(doc_id)
        out.append({"id": doc_id.strip(), "text": text.strip()})
    return out


def load_reference(path: Path) -> list[dict]:
    records = _load_jsonl(path)
    out: list[dict] = []
    for i, record in enumerate(records, start=1):
        qid = record.get("id") or f"ref_{i}"
        question = record.get("question")
        answer = record.get("answer")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Line {i} of {path}: missing question")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Line {i} of {path}: missing answer")
        out.append(
            {
                "id": str(qid).strip(),
                "question": question.strip(),
                "answer": answer.strip(),
                "text": f"Q: {question.strip()}\nA: {answer.strip()}",
            }
        )
    return out
