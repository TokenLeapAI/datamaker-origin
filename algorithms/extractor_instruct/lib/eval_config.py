"""Load and validate grading (eval) configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

REQUIRED_KEYS = (
    "gold",
    "pred",
    "output_dir",
    "scores_output",
    "summary_output",
    "run_log",
    "objective_only",
    "self_grade",
    "model",
    "temperature",
    "max_tokens",
    "reasoning",
)

ALLOWED_KEYS = REQUIRED_KEYS
REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


@dataclass(frozen=True)
class EvalConfig:
    gold: Path
    pred: Path
    output_dir: Path
    scores_output: Path
    summary_output: Path
    run_log: Path
    objective_only: bool
    self_grade: bool
    model: str
    temperature: float
    max_tokens: int
    reasoning: str


def _require_mapping(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping")
    return raw


def _resolve_path(config_dir: Path, value: Any, key: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string path")
    path = Path(value)
    if not path.is_absolute():
        path = (config_dir / path).resolve()
    return path


def load_eval_config(path: Path) -> EvalConfig:
    raw = _require_mapping(yaml.safe_load(path.read_text(encoding="utf-8")))
    unknown = set(raw) - set(ALLOWED_KEYS)
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    missing = [key for key in REQUIRED_KEYS if key not in raw]
    if missing:
        raise ValueError(f"Missing config keys: {missing}")

    config_dir = path.parent
    reasoning = str(raw["reasoning"])
    if reasoning not in REASONING_EFFORTS:
        raise ValueError(f"reasoning must be one of {REASONING_EFFORTS}")

    return EvalConfig(
        gold=_resolve_path(config_dir, raw["gold"], "gold"),
        pred=_resolve_path(config_dir, raw["pred"], "pred"),
        output_dir=_resolve_path(config_dir, raw["output_dir"], "output_dir"),
        scores_output=Path(str(raw["scores_output"])),
        summary_output=Path(str(raw["summary_output"])),
        run_log=Path(str(raw["run_log"])),
        objective_only=bool(raw["objective_only"]),
        self_grade=bool(raw["self_grade"]),
        model=str(raw["model"]),
        temperature=float(raw["temperature"]),
        max_tokens=int(raw["max_tokens"]),
        reasoning=reasoning,
    )


def bind_eval_output_dir(config: EvalConfig) -> EvalConfig:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"eval-{stamp}"
    if run_dir.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run_dir = config.output_dir / f"eval-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        scores_output=run_dir / config.scores_output.name,
        summary_output=run_dir / config.summary_output.name,
        run_log=run_dir / config.run_log.name,
    )
