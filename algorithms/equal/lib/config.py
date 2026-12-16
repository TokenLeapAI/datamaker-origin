"""Load and validate EQUAL configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES = {"extract": "extract.md", "refine": "refine.md"}

REQUIRED_KEYS = (
    "documents",
    "reference",
    "output_dir",
    "qa_output",
    "rejected_output",
    "run_log",
    "prompt_extract",
    "prompt_refine",
    "warmup_docs",
    "n_clusters",
    "docs_per_pull",
    "max_pairs",
    "extract_ratio",
    "model",
    "extract_temperature",
    "refine_temperature",
    "extract_max_tokens",
    "refine_max_tokens",
    "reasoning",
    "workers",
)
ALLOWED_KEYS = REQUIRED_KEYS
REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


@dataclass(frozen=True)
class EqualConfig:
    documents: Path
    reference: Path
    output_dir: Path
    qa_output: Path
    rejected_output: Path
    run_log: Path
    prompt_extract: str
    prompt_extract_path: Path
    prompt_refine: str
    prompt_refine_path: Path
    warmup_docs: int
    n_clusters: int
    docs_per_pull: int
    max_pairs: int
    extract_ratio: float
    model: str
    extract_temperature: float
    refine_temperature: float
    extract_max_tokens: int
    refine_max_tokens: int
    reasoning: bool | str | int | dict[str, Any] | None
    workers: int


def _require_str(data: dict[str, Any], key: str) -> str:
    value = data[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Config key '{key}' must be a non-empty string")
    return value.strip()


def _require_int(data: dict[str, Any], key: str, *, minimum: int | None = None) -> int:
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Config key '{key}' must be an int")
    if minimum is not None and value < minimum:
        raise ValueError(f"Config key '{key}' must be >= {minimum}")
    return value


def _require_float(data: dict[str, Any], key: str) -> float:
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Config key '{key}' must be a number")
    return float(value)


def _require_reasoning(data: dict[str, Any], key: str) -> bool | str | int | dict[str, Any] | None:
    value = data[key]
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        if value < 0:
            raise ValueError(f"Config key '{key}' int must be non-negative")
        return value
    if isinstance(value, str):
        stripped = value.strip().lower()
        if stripped in REASONING_EFFORTS:
            return stripped
        raise ValueError(f"Config key '{key}' string must be one of {REASONING_EFFORTS}")
    if isinstance(value, dict):
        return value
    raise ValueError(f"Config key '{key}' has unsupported reasoning type")


def _resolve_path(config_dir: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = (config_dir / path).resolve()
    return path


def _require_basename(raw: dict[str, Any], key: str) -> Path:
    value = _require_str(raw, key)
    name = Path(value).name
    if not name or name in {".", ".."} or name != value:
        raise ValueError(f"Config key '{key}' must be a file name, not a path")
    return Path(name)


def _resolve_prompt(name: str) -> Path:
    if name not in PROMPT_TEMPLATES:
        raise ValueError(f"Unknown prompt name '{name}'")
    path = _PROMPTS_DIR / PROMPT_TEMPLATES[name]
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path


def bind_run_output_dir(config: EqualConfig, *, timestamp: str | None = None) -> EqualConfig:
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        qa_output=run_dir / config.qa_output.name,
        rejected_output=run_dir / config.rejected_output.name,
        run_log=run_dir / config.run_log.name,
    )


def load_config(path: Path) -> EqualConfig:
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
    for key, expected in (("prompt_extract", "extract"), ("prompt_refine", "refine")):
        if _require_str(raw, key) != expected:
            raise ValueError(f"Config key '{key}' must be '{expected}'")
    ratio = _require_float(raw, "extract_ratio")
    if not 0.0 < ratio <= 1.0:
        raise ValueError("extract_ratio must be in (0,1]")
    return EqualConfig(
        documents=_resolve_path(config_dir, _require_str(raw, "documents")),
        reference=_resolve_path(config_dir, _require_str(raw, "reference")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        qa_output=_require_basename(raw, "qa_output"),
        rejected_output=_require_basename(raw, "rejected_output"),
        run_log=_require_basename(raw, "run_log"),
        prompt_extract="extract",
        prompt_extract_path=_resolve_prompt("extract"),
        prompt_refine="refine",
        prompt_refine_path=_resolve_prompt("refine"),
        warmup_docs=_require_int(raw, "warmup_docs", minimum=1),
        n_clusters=_require_int(raw, "n_clusters", minimum=1),
        docs_per_pull=_require_int(raw, "docs_per_pull", minimum=1),
        max_pairs=_require_int(raw, "max_pairs", minimum=1),
        extract_ratio=ratio,
        model=_require_str(raw, "model"),
        extract_temperature=_require_float(raw, "extract_temperature"),
        refine_temperature=_require_float(raw, "refine_temperature"),
        extract_max_tokens=_require_int(raw, "extract_max_tokens", minimum=1),
        refine_max_tokens=_require_int(raw, "refine_max_tokens", minimum=1),
        reasoning=_require_reasoning(raw, "reasoning"),
        workers=_require_int(raw, "workers", minimum=1),
    )
