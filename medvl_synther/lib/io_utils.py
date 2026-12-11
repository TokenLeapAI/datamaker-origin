"""JSONL / prompt / image helpers for MedVLSynther."""

from __future__ import annotations

import base64
import json
import mimetypes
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


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [("" if item is None else str(item)) for item in value]
    return [str(value)]


def _as_context(value: Any) -> list[list[str]]:
    if value is None:
        return []
    if isinstance(value, list):
        if not value:
            return []
        if value and isinstance(value[0], list):
            return [[("" if x is None else str(x)) for x in group] for group in value]
        return [[("" if x is None else str(x)) for x in value]]
    return [[str(value)]]


def validate_figure_record(record: dict, *, line_no: int, path: Path) -> dict:
    if "id" not in record:
        raise ValueError(f"Line {line_no} of {path}: figure must include 'id'")
    fig_id = record["id"]
    if not isinstance(fig_id, str) or not fig_id.strip():
        raise ValueError(f"Line {line_no} of {path}: 'id' must be a non-empty string")

    captions = _as_str_list(record.get("caption"))
    if not any(cap.strip() for cap in captions):
        raise ValueError(f"Line {line_no} of {path}: 'caption' must include non-empty text")

    image_paths = _as_str_list(record.get("image_paths") or record.get("images"))
    cleaned = {
        "id": fig_id.strip(),
        "caption": captions,
        "context": _as_context(record.get("context")),
        "image_paths": image_paths,
        "image_primary_label": _as_str_list(record.get("image_primary_label")),
        "image_secondary_label": _as_str_list(record.get("image_secondary_label")),
    }
    for key, value in record.items():
        if key not in cleaned:
            cleaned[key] = value
    return cleaned


def load_figures_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Figures JSONL file not found: {path}")
    records: list[dict] = []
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
        record = validate_figure_record(record, line_no=line_no, path=path)
        if record["id"] in seen:
            raise ValueError(f"Duplicate id '{record['id']}' on line {line_no} of {path}")
        seen.add(record["id"])
        records.append(record)
    if not records:
        raise ValueError(f"No figure records found in {path}")
    return records


def load_eval_stems(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"Eval stems JSONL file not found: {path}")
    stems: list[str] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        line = line.strip("\r").strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
        if isinstance(record, dict):
            text = record.get("question") or record.get("stem") or record.get("text")
        elif isinstance(record, str):
            text = record
        else:
            raise ValueError(f"Expected object or string on line {line_no} of {path}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Line {line_no} of {path}: empty eval stem")
        stems.append(text.strip())
    return stems


def resolve_image_path(raw: str, *, project_dir: Path, figures_path: Path) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    candidates = [
        (project_dir / path).resolve(),
        (figures_path.parent / path).resolve(),
        (Path.cwd() / path).resolve(),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def image_to_data_url(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    mime, _ = mimetypes.guess_type(str(path))
    if not mime:
        mime = "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def load_done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done: set[str] = set()
    for line in path.read_text(encoding="utf-8").split("\n"):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and isinstance(record.get("id"), str):
            done.add(record["id"])
    return done
