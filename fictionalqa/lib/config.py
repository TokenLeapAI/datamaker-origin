"""Load and validate FictionalQA configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

STYLE_NAMES = ("news", "social", "encyclopedia", "corporate", "blog")
REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")

REQUIRED_KEYS = (
    "output_dir",
    "inspiration_words",
    "seeds_output",
    "fictsheets_output",
    "fictions_output",
    "fict_qa_output",
    "blind_grades_output",
    "informed_grades_output",
    "filtered_qa_output",
    "mcq_output",
    "completion_output",
    "run_log",
    "n_seeds",
    "n_inspiration_words",
    "year_min",
    "year_max",
    "documents_per_style",
    "qa_per_fiction",
    "model",
    "seed_temperature",
    "fictsheet_temperature",
    "fiction_temperature",
    "qa_temperature",
    "attempt_temperature",
    "grade_temperature",
    "mcq_temperature",
    "seed_max_tokens",
    "fictsheet_max_tokens",
    "fiction_max_tokens",
    "qa_max_tokens",
    "attempt_max_tokens",
    "grade_max_tokens",
    "mcq_max_tokens",
    "reasoning",
    "workers",
    "random_seed",
)

ALLOWED_KEYS = REQUIRED_KEYS


@dataclass(frozen=True)
class FictionalQAConfig:
    output_dir: Path
    inspiration_words: Path
    seeds_output: Path
    fictsheets_output: Path
    fictions_output: Path
    fict_qa_output: Path
    blind_grades_output: Path
    informed_grades_output: Path
    filtered_qa_output: Path
    mcq_output: Path
    completion_output: Path
    run_log: Path
    n_seeds: int
    n_inspiration_words: int
    year_min: int
    year_max: int
    documents_per_style: dict[str, int]
    qa_per_fiction: int
    model: str
    seed_temperature: float
    fictsheet_temperature: float
    fiction_temperature: float
    qa_temperature: float
    attempt_temperature: float
    grade_temperature: float
    mcq_temperature: float
    seed_max_tokens: int
    fictsheet_max_tokens: int
    fiction_max_tokens: int
    qa_max_tokens: int
    attempt_max_tokens: int
    grade_max_tokens: int
    mcq_max_tokens: int
    reasoning: bool | str | int | dict[str, Any] | None
    workers: int
    random_seed: int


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
    if not name or name in {".", ".."}:
        raise ValueError(f"Config key '{key}' must be a file name")
    return Path(name)


def load_config(path: Path) -> FictionalQAConfig:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping")

    unknown = set(raw) - set(ALLOWED_KEYS)
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    missing = set(REQUIRED_KEYS) - set(raw)
    if missing:
        raise ValueError(f"Missing config keys: {sorted(missing)}")

    config_dir = path.parent.resolve()
    docs_raw = raw["documents_per_style"]
    if not isinstance(docs_raw, dict):
        raise ValueError("documents_per_style must be a mapping")
    documents_per_style: dict[str, int] = {}
    for style in STYLE_NAMES:
        if style not in docs_raw:
            raise ValueError(f"documents_per_style missing style '{style}'")
        count = docs_raw[style]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"documents_per_style.{style} must be an int >= 0")
        documents_per_style[style] = count
    if sum(documents_per_style.values()) < 1:
        raise ValueError("documents_per_style must request at least one document")

    year_min = _require_int(raw, "year_min")
    year_max = _require_int(raw, "year_max")
    if year_max < year_min:
        raise ValueError("year_max must be >= year_min")

    return FictionalQAConfig(
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        inspiration_words=_resolve_path(config_dir, _require_str(raw, "inspiration_words")),
        seeds_output=_require_basename(raw, "seeds_output"),
        fictsheets_output=_require_basename(raw, "fictsheets_output"),
        fictions_output=_require_basename(raw, "fictions_output"),
        fict_qa_output=_require_basename(raw, "fict_qa_output"),
        blind_grades_output=_require_basename(raw, "blind_grades_output"),
        informed_grades_output=_require_basename(raw, "informed_grades_output"),
        filtered_qa_output=_require_basename(raw, "filtered_qa_output"),
        mcq_output=_require_basename(raw, "mcq_output"),
        completion_output=_require_basename(raw, "completion_output"),
        run_log=_require_basename(raw, "run_log"),
        n_seeds=_require_int(raw, "n_seeds", minimum=1),
        n_inspiration_words=_require_int(raw, "n_inspiration_words", minimum=1),
        year_min=year_min,
        year_max=year_max,
        documents_per_style=documents_per_style,
        qa_per_fiction=_require_int(raw, "qa_per_fiction", minimum=1),
        model=_require_str(raw, "model"),
        seed_temperature=_require_float(raw, "seed_temperature"),
        fictsheet_temperature=_require_float(raw, "fictsheet_temperature"),
        fiction_temperature=_require_float(raw, "fiction_temperature"),
        qa_temperature=_require_float(raw, "qa_temperature"),
        attempt_temperature=_require_float(raw, "attempt_temperature"),
        grade_temperature=_require_float(raw, "grade_temperature"),
        mcq_temperature=_require_float(raw, "mcq_temperature"),
        seed_max_tokens=_require_int(raw, "seed_max_tokens", minimum=1),
        fictsheet_max_tokens=_require_int(raw, "fictsheet_max_tokens", minimum=1),
        fiction_max_tokens=_require_int(raw, "fiction_max_tokens", minimum=1),
        qa_max_tokens=_require_int(raw, "qa_max_tokens", minimum=1),
        attempt_max_tokens=_require_int(raw, "attempt_max_tokens", minimum=1),
        grade_max_tokens=_require_int(raw, "grade_max_tokens", minimum=1),
        mcq_max_tokens=_require_int(raw, "mcq_max_tokens", minimum=1),
        reasoning=_require_reasoning(raw, "reasoning"),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=_require_int(raw, "random_seed"),
    )


def bind_run_output_dir(config: FictionalQAConfig, run_dir: Path | None = None) -> FictionalQAConfig:
    if run_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        seeds_output=run_dir / config.seeds_output.name,
        fictsheets_output=run_dir / config.fictsheets_output.name,
        fictions_output=run_dir / config.fictions_output.name,
        fict_qa_output=run_dir / config.fict_qa_output.name,
        blind_grades_output=run_dir / config.blind_grades_output.name,
        informed_grades_output=run_dir / config.informed_grades_output.name,
        filtered_qa_output=run_dir / config.filtered_qa_output.name,
        mcq_output=run_dir / config.mcq_output.name,
        completion_output=run_dir / config.completion_output.name,
        run_log=run_dir / config.run_log.name,
    )


def prompt_path(name: str) -> Path:
    path = _PROMPTS_DIR / f"{Path(name).stem}.md"
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path
