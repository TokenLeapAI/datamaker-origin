"""Load and validate Active Reading configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

REQUIRED_KEYS = (
    "documents",
    "replay",
    "output_dir",
    "strategies_output",
    "synthetic_output",
    "mixture_output",
    "completion_output",
    "run_log",
    "strategy_mode",
    "prompt_strategy_agnostic",
    "prompt_strategy_specific",
    "prompt_instantiate",
    "strategies_per_doc",
    "replay_mix_ratio",
    "model",
    "temperature",
    "max_tokens",
    "reasoning",
    "workers",
    "random_seed",
)

ALLOWED_KEYS = REQUIRED_KEYS
STRATEGY_MODES = ("agnostic", "specific")
REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


@dataclass(frozen=True)
class ActiveReadingConfig:
    documents: Path
    replay: Path
    output_dir: Path
    strategies_output: Path
    synthetic_output: Path
    mixture_output: Path
    completion_output: Path
    run_log: Path
    strategy_mode: str
    prompt_strategy_agnostic: Path
    prompt_strategy_specific: Path
    prompt_instantiate: Path
    strategies_per_doc: int
    replay_mix_ratio: float
    model: str
    temperature: float
    max_tokens: int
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


def _resolve_prompt(name: str) -> Path:
    stem = Path(name).stem
    path = _PROMPTS_DIR / f"{stem}.md"
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path


def load_config(path: Path) -> ActiveReadingConfig:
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
    mode = _require_str(raw, "strategy_mode").lower()
    if mode not in STRATEGY_MODES:
        raise ValueError(f"strategy_mode must be one of {STRATEGY_MODES}")

    replay_mix_ratio = _require_float(raw, "replay_mix_ratio")
    if replay_mix_ratio < 0 or replay_mix_ratio >= 1:
        raise ValueError("replay_mix_ratio must be in [0, 1)")

    return ActiveReadingConfig(
        documents=_resolve_path(config_dir, _require_str(raw, "documents")),
        replay=_resolve_path(config_dir, _require_str(raw, "replay")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        strategies_output=_require_basename(raw, "strategies_output"),
        synthetic_output=_require_basename(raw, "synthetic_output"),
        mixture_output=_require_basename(raw, "mixture_output"),
        completion_output=_require_basename(raw, "completion_output"),
        run_log=_require_basename(raw, "run_log"),
        strategy_mode=mode,
        prompt_strategy_agnostic=_resolve_prompt(_require_str(raw, "prompt_strategy_agnostic")),
        prompt_strategy_specific=_resolve_prompt(_require_str(raw, "prompt_strategy_specific")),
        prompt_instantiate=_resolve_prompt(_require_str(raw, "prompt_instantiate")),
        strategies_per_doc=_require_int(raw, "strategies_per_doc", minimum=1),
        replay_mix_ratio=replay_mix_ratio,
        model=_require_str(raw, "model"),
        temperature=_require_float(raw, "temperature"),
        max_tokens=_require_int(raw, "max_tokens", minimum=1),
        reasoning=_require_reasoning(raw, "reasoning"),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=_require_int(raw, "random_seed"),
    )


def bind_run_output_dir(config: ActiveReadingConfig, run_dir: Path | None = None) -> ActiveReadingConfig:
    if run_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        strategies_output=run_dir / config.strategies_output.name,
        synthetic_output=run_dir / config.synthetic_output.name,
        mixture_output=run_dir / config.mixture_output.name,
        completion_output=run_dir / config.completion_output.name,
        run_log=run_dir / config.run_log.name,
    )
