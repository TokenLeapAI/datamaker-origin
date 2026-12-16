"""JSONL / PDF / prompt I/O for RAFT."""

from __future__ import annotations

import json
from pathlib import Path

from lib.pdf import extract_pdf_text, pdf_document_id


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


def _document_from_pdf(path: Path) -> dict:
    text = extract_pdf_text(path)
    if not text:
        raise ValueError(f"No extractable text in PDF: {path}")
    return {"id": pdf_document_id(path), "text": text}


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


def load_documents_pdf(path: Path) -> list[dict]:
    """Load one PDF file or all ``*.pdf`` files under a directory (non-recursive)."""
    if path.is_dir():
        pdf_paths = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")
        if not pdf_paths:
            raise ValueError(f"No PDF files found in directory: {path}")
        records: list[dict] = []
        seen_ids: set[str] = set()
        for pdf_path in pdf_paths:
            record = _document_from_pdf(pdf_path)
            if record["id"] in seen_ids:
                raise ValueError(
                    f"Duplicate PDF document id '{record['id']}' from {pdf_path} "
                    f"(filename stems must be unique in {path})"
                )
            seen_ids.add(record["id"])
            records.append(record)
        return records

    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path}")
    return [_document_from_pdf(path)]


def load_documents(path: Path) -> list[dict]:
    """Load domain documents from JSONL, a PDF file, or a directory of PDFs."""
    if path.is_dir():
        return load_documents_pdf(path)
    if not path.exists():
        raise FileNotFoundError(f"Documents path not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return load_documents_jsonl(path)
    if suffix == ".pdf":
        return load_documents_pdf(path)
    raise ValueError(
        f"Unsupported documents path '{path}': use .jsonl, .pdf, or a directory of PDFs"
    )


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


def load_done_triplet_keys(path: Path) -> set[tuple[int, str]]:
    """Return (chunk_id, question) already present in triplets output."""
    done: set[tuple[int, str]] = set()
    for line_no, record in enumerate(load_jsonl_records(path), start=1):
        chunk_id = record.get("chunk_id")
        question = record.get("question")
        if not isinstance(chunk_id, int):
            raise ValueError(
                f"Existing triplet line {line_no} of {path} must include int 'chunk_id'"
            )
        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                f"Existing triplet line {line_no} of {path} must include non-empty 'question'"
            )
        done.add((chunk_id, question.strip()))
    return done


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
