"""Load and validate Webscale-RL configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "filter": "filter.md",
    "identifier": "identifier.md",
    "generator": "generator.md",
    "checker": "checker.md",
    "fewshot_example": "fewshot_example.md",
}

REQUIRED_KEYS = (
    "documents",
    "fewshot_dir",
    "output_dir",
    "corpus_output",
    "rejected_output",
    "run_log",
    "prompt_filter",
    "prompt_identifier",
    "prompt_generator",
    "prompt_checker",
    "prompt_fewshot_example",
    "min_tokens",
    "max_personas",
    "num_fewshot",
    "seed",
    "model",
    "filter_temperature",
    "identifier_temperature",
    "generator_temperature",
    "checker_temperature",
    "filter_max_tokens",
    "identifier_max_tokens",
    "generator_max_tokens",
    "checker_max_tokens",
    "reasoning",
    "workers",
)

ALLOWED_KEYS = REQUIRED_KEYS

REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


@dataclass(frozen=True)
class WebscaleRlConfig:
    documents: Path
    fewshot_dir: Path
    output_dir: Path
    corpus_output: Path
    rejected_output: Path
    run_log: Path
    prompt_filter: str
    prompt_filter_path: Path
    prompt_identifier: str
    prompt_identifier_path: Path
    prompt_generator: str
    prompt_generator_path: Path
    prompt_checker: str
    prompt_checker_path: Path
    prompt_fewshot_example: str
    prompt_fewshot_example_path: Path
    min_tokens: int
    max_personas: int
    num_fewshot: int
    seed: int
    model: str
    filter_temperature: float
    identifier_temperature: float
    generator_temperature: float
    checker_temperature: float
    filter_max_tokens: int
    identifier_max_tokens: int
    generator_max_tokens: int
    checker_max_tokens: int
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
        known = ", ".join(sorted(PROMPT_TEMPLATES))
        raise ValueError(f"Unknown prompt name '{name}'. Known: {known}")
    path = _PROMPTS_DIR / PROMPT_TEMPLATES[name]
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path


def bind_run_output_dir(
    config: WebscaleRlConfig,
    *,
    timestamp: str | None = None,
) -> WebscaleRlConfig:
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        corpus_output=run_dir / config.corpus_output.name,
        rejected_output=run_dir / config.rejected_output.name,
        run_log=run_dir / config.run_log.name,
    )


def load_config(path: Path) -> WebscaleRlConfig:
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
    for key, expected in (
        ("prompt_filter", "filter"),
        ("prompt_identifier", "identifier"),
        ("prompt_generator", "generator"),
        ("prompt_checker", "checker"),
        ("prompt_fewshot_example", "fewshot_example"),
    ):
        value = _require_str(raw, key)
        if value != expected:
            raise ValueError(f"Config key '{key}' must be '{expected}'")

    return WebscaleRlConfig(
        documents=_resolve_path(config_dir, _require_str(raw, "documents")),
        fewshot_dir=_resolve_path(config_dir, _require_str(raw, "fewshot_dir")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        corpus_output=_require_basename(raw, "corpus_output"),
        rejected_output=_require_basename(raw, "rejected_output"),
        run_log=_require_basename(raw, "run_log"),
        prompt_filter="filter",
        prompt_filter_path=_resolve_prompt("filter"),
        prompt_identifier="identifier",
        prompt_identifier_path=_resolve_prompt("identifier"),
        prompt_generator="generator",
        prompt_generator_path=_resolve_prompt("generator"),
        prompt_checker="checker",
        prompt_checker_path=_resolve_prompt("checker"),
        prompt_fewshot_example="fewshot_example",
        prompt_fewshot_example_path=_resolve_prompt("fewshot_example"),
        min_tokens=_require_int(raw, "min_tokens", minimum=0),
        max_personas=_require_int(raw, "max_personas", minimum=1),
        num_fewshot=_require_int(raw, "num_fewshot", minimum=1),
        seed=_require_int(raw, "seed", minimum=0),
        model=_require_str(raw, "model"),
        filter_temperature=_require_float(raw, "filter_temperature"),
        identifier_temperature=_require_float(raw, "identifier_temperature"),
        generator_temperature=_require_float(raw, "generator_temperature"),
        checker_temperature=_require_float(raw, "checker_temperature"),
        filter_max_tokens=_require_int(raw, "filter_max_tokens", minimum=1),
        identifier_max_tokens=_require_int(raw, "identifier_max_tokens", minimum=1),
        generator_max_tokens=_require_int(raw, "generator_max_tokens", minimum=1),
        checker_max_tokens=_require_int(raw, "checker_max_tokens", minimum=1),
        reasoning=_require_reasoning(raw, "reasoning"),
        workers=_require_int(raw, "workers", minimum=1),
    )
