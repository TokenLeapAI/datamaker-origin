"""JSONL / prompt I/O for Sci2Pol-Corpus curation."""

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


def _require_nonempty_str(record: dict, key: str, *, line_no: int, path: Path) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Line {line_no} of {path}: '{key}' must be a non-empty string"
        )
    return value.strip()


def _optional_str(record: dict, key: str) -> str | None:
    value = record.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Field '{key}' must be a string or null")
    stripped = value.strip()
    return stripped if stripped else None


def validate_candidate(record: dict, *, line_no: int, path: Path) -> dict:
    cand_id = _require_nonempty_str(record, "id", line_no=line_no, path=path)
    policy_id = _require_nonempty_str(record, "policy_id", line_no=line_no, path=path)
    policy_text = _require_nonempty_str(record, "policy_text", line_no=line_no, path=path)
    paper_id = _require_nonempty_str(record, "paper_id", line_no=line_no, path=path)
    paper_title = _require_nonempty_str(record, "paper_title", line_no=line_no, path=path)

    page_count = record.get("policy_page_count")
    if isinstance(page_count, bool) or not isinstance(page_count, int) or page_count < 1:
        raise ValueError(
            f"Line {line_no} of {path}: 'policy_page_count' must be an int >= 1"
        )

    cited = record.get("cited_paper_count")
    if isinstance(cited, bool) or not isinstance(cited, int) or cited < 0:
        raise ValueError(
            f"Line {line_no} of {path}: 'cited_paper_count' must be an int >= 0"
        )

    # Abstract may be empty string to simulate SciSciNet miss → later drop.
    abstract = record.get("paper_abstract")
    if abstract is None:
        abstract = ""
    if not isinstance(abstract, str):
        raise ValueError(f"Line {line_no} of {path}: 'paper_abstract' must be a string")

    full_text = record.get("paper_full_text")
    if not isinstance(full_text, str):
        raise ValueError(f"Line {line_no} of {path}: 'paper_full_text' must be a string")

    cleaned = {
        "id": cand_id,
        "policy_id": policy_id,
        "policy_text": policy_text,
        "policy_page_count": page_count,
        "cited_paper_count": cited,
        "paper_id": paper_id,
        "paper_title": paper_title,
        "paper_abstract": abstract.strip(),
        "paper_full_text": full_text.strip(),
        "executive_summary": _optional_str(record, "executive_summary"),
        "remaining_policy_text": _optional_str(record, "remaining_policy_text"),
    }
    return cleaned


def load_candidates(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Candidates JSONL file not found: {path}")
    records: list[dict] = []
    seen: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        line = line.strip("\r").strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"Expected JSON object on line {line_no} of {path}")
        record = validate_candidate(raw, line_no=line_no, path=path)
        if record["id"] in seen:
            raise ValueError(f"Duplicate id '{record['id']}' on line {line_no} of {path}")
        seen.add(record["id"])
        records.append(record)
    if not records:
        raise ValueError(f"No candidate records found in {path}")
    return records


def validate_expert_ref(record: dict, *, line_no: int, path: Path) -> dict:
    return {
        "id": _require_nonempty_str(record, "id", line_no=line_no, path=path),
        "paper_text": _require_nonempty_str(record, "paper_text", line_no=line_no, path=path),
        "brief_text": _require_nonempty_str(record, "brief_text", line_no=line_no, path=path),
    }


def load_expert_refs(path: Path, *, expected: int = 3) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Expert refs JSONL file not found: {path}")
    records: list[dict] = []
    seen: set[str] = set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        line = line.strip("\r").strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"Expected JSON object on line {line_no} of {path}")
        record = validate_expert_ref(raw, line_no=line_no, path=path)
        if record["id"] in seen:
            raise ValueError(f"Duplicate id '{record['id']}' on line {line_no} of {path}")
        seen.add(record["id"])
        records.append(record)
    if len(records) < expected:
        raise ValueError(
            f"Need at least {expected} expert refs in {path}; got {len(records)}"
        )
    return records[:expected]


def load_done_corpus_ids(path: Path) -> set[str]:
    """Return corpus record ids already present in output (resume)."""
    done: set[str] = set()
    for line_no, record in enumerate(load_jsonl_records(path), start=1):
        record_id = record.get("id")
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(
                f"Existing corpus line {line_no} of {path} must include non-empty 'id'"
            )
        done.add(record_id.strip())
    return done
