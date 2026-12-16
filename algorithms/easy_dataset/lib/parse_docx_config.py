"""Load and validate DOCX → Markdown parse configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

REQUIRED_KEYS = (
    "docx_glob",
    "output_dir",
    "run_log",
    "write_markdown",
    "write_html",
)

ALLOWED_KEYS = REQUIRED_KEYS

OUTPUT_FILES = {
    "documents": "documents.jsonl",
}


@dataclass(frozen=True)
class ParseDocxConfig:
    docx_glob: str
    config_dir: Path
    output_dir: Path
    run_log: Path
    write_markdown: bool
    write_html: bool
    output_files: dict[str, Path]


def _require_str(data: dict[str, Any], key: str) -> str:
    value = data[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Config key '{key}' must be a non-empty string")
    return value.strip()


def _require_bool(data: dict[str, Any], key: str) -> bool:
    value = data[key]
    if not isinstance(value, bool):
        raise ValueError(f"Config key '{key}' must be a boolean")
    return value


def _require_basename(raw: dict[str, Any], key: str) -> Path:
    value = _require_str(raw, key)
    name = Path(value).name
    if not name or name in {".", ".."}:
        raise ValueError(f"Config key '{key}' must be a non-empty filename")
    return Path(name)


def _resolve_path(config_dir: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = (config_dir / path).resolve()
    return path


def bind_parse_output_dir(
    config: ParseDocxConfig,
    *,
    timestamp: str | None = None,
) -> ParseDocxConfig:
    """Create ``output_dir/parse-<timestamp>/`` and point output paths inside it."""
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"parse-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    output_files = {name: run_dir / filename for name, filename in OUTPUT_FILES.items()}
    return replace(
        config,
        output_dir=run_dir,
        run_log=run_dir / config.run_log.name,
        output_files=output_files,
    )


def load_parse_docx_config(path: Path) -> ParseDocxConfig:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a mapping: {path}")

    unknown = set(raw) - set(ALLOWED_KEYS)
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    missing = set(REQUIRED_KEYS) - set(raw)
    if missing:
        raise ValueError(f"Missing required config keys: {sorted(missing)}")

    config_dir = path.parent.resolve()
    return ParseDocxConfig(
        docx_glob=_require_str(raw, "docx_glob"),
        config_dir=config_dir,
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        run_log=_require_basename(raw, "run_log"),
        write_markdown=_require_bool(raw, "write_markdown"),
        write_html=_require_bool(raw, "write_html"),
        output_files={},
    )
