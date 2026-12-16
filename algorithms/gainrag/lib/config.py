"""Load and validate GainRAG gain-signal synthesis configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from lib.prompts import TASK_INSTRUCTIONS

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "pseudo_passage": "pseudo_passage.md",
}

REQUIRED_KEYS = (
    "seed_data",
    "output_dir",
    "gain_output",
    "selector_output",
    "run_log",
    "prompt_pseudo_passage",
    "task",
    "top_k_passages",
    "alpha",
    "model",
    "temperature",
    "top_p",
    "max_tokens",
    "reasoning",
    "workers",
    "random_seed",
)

ALLOWED_KEYS = REQUIRED_KEYS

REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


@dataclass(frozen=True)
class PipelineConfig:
    seed_data: Path
    output_dir: Path
    gain_output: Path
    selector_output: Path
    run_log: Path
    prompt_pseudo_passage: str
    prompt_pseudo_passage_path: Path
    task: str
    top_k_passages: int
    alpha: float
    model: str
    temperature: float
    top_p: float
    max_tokens: int
    reasoning: bool | str | int | dict[str, Any] | None
    workers: int
    random_seed: int | None


def _require_str(raw: dict[str, Any], key: str) -> str:
    value = raw[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Config key '{key}' must be a non-empty string")
    return value.strip()


def _require_int(raw: dict[str, Any], key: str, *, minimum: int | None = None) -> int:
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Config key '{key}' must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"Config key '{key}' must be >= {minimum}")
    return value


def _require_float(raw: dict[str, Any], key: str) -> float:
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Config key '{key}' must be a number")
    return float(value)


def _parse_reasoning(raw: dict[str, Any]) -> bool | str | int | dict[str, Any] | None:
    value = raw["reasoning"]
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in REASONING_EFFORTS:
            return cleaned
        raise ValueError(
            "Config key 'reasoning' string must be one of: "
            + ", ".join(REASONING_EFFORTS)
        )
    if isinstance(value, int) and not isinstance(value, bool):
        if value < 0:
            raise ValueError("Config key 'reasoning' int must be non-negative")
        return value
    if isinstance(value, dict):
        return value
    raise ValueError("Config key 'reasoning' has unsupported type")


def _parse_random_seed(raw: dict[str, Any]) -> int | None:
    value = raw["random_seed"]
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            "Config key 'random_seed' must be an integer or null "
            "(null generates a seed at run time)"
        )
    return value


def _resolve_path(config_dir: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = (config_dir / path).resolve()
    return path


def _require_basename(raw: dict[str, Any], key: str) -> Path:
    value = _require_str(raw, key)
    name = Path(value).name
    if not name or name in {".", ".."}:
        raise ValueError(f"Config key '{key}' must be a non-empty filename")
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
    config: PipelineConfig,
    *,
    timestamp: str | None = None,
) -> PipelineConfig:
    """Create ``output_dir/run-<timestamp>/`` and point outputs inside it."""
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        gain_output=run_dir / config.gain_output.name,
        selector_output=run_dir / config.selector_output.name,
        run_log=run_dir / config.run_log.name,
    )


def load_config(config_path: Path) -> PipelineConfig:
    config_path = config_path.resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a YAML mapping: {config_path}")

    missing = [key for key in REQUIRED_KEYS if key not in raw]
    if missing:
        raise ValueError(f"Missing required config key(s): {', '.join(missing)}")
    extra = [key for key in raw if key not in ALLOWED_KEYS]
    if extra:
        raise ValueError(f"Unknown config key(s): {', '.join(extra)}")

    config_dir = config_path.parent
    task = _require_str(raw, "task")
    if task not in TASK_INSTRUCTIONS:
        raise ValueError(
            "Config key 'task' must be one of: "
            + ", ".join(sorted(TASK_INSTRUCTIONS))
        )

    alpha = _require_float(raw, "alpha")
    if alpha < 0:
        raise ValueError("Config key 'alpha' must be >= 0")

    prompt_pseudo = _require_str(raw, "prompt_pseudo_passage")

    return PipelineConfig(
        seed_data=_resolve_path(config_dir, _require_str(raw, "seed_data")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        gain_output=_require_basename(raw, "gain_output"),
        selector_output=_require_basename(raw, "selector_output"),
        run_log=_require_basename(raw, "run_log"),
        prompt_pseudo_passage=prompt_pseudo,
        prompt_pseudo_passage_path=_resolve_prompt(prompt_pseudo),
        task=task,
        top_k_passages=_require_int(raw, "top_k_passages", minimum=1),
        alpha=alpha,
        model=_require_str(raw, "model"),
        temperature=_require_float(raw, "temperature"),
        top_p=_require_float(raw, "top_p"),
        max_tokens=_require_int(raw, "max_tokens", minimum=1),
        reasoning=_parse_reasoning(raw),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=_parse_random_seed(raw),
    )
