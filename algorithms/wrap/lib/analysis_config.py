"""Load and validate WRAP Appendix C analysis configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

REQUIRED_KEYS = (
    "real_docs",
    "synthetic",
    "output_dir",
    "analysis_output",
    "run_log",
    "embedding_model",
    "device",
    "remove_outliers",
    "outlier_z",
)

ALLOWED_KEYS = REQUIRED_KEYS


@dataclass(frozen=True)
class AnalysisConfig:
    real_docs: Path
    synthetic: Path
    output_dir: Path
    analysis_output: Path
    run_log: Path
    embedding_model: str
    device: str
    remove_outliers: bool
    outlier_z: float


def _require_str(data: dict[str, Any], key: str) -> str:
    value = data[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Config key '{key}' must be a non-empty string")
    return value.strip()


def _require_bool(data: dict[str, Any], key: str) -> bool:
    value = data[key]
    if not isinstance(value, bool):
        raise ValueError(f"Config key '{key}' must be a bool")
    return value


def _require_float(data: dict[str, Any], key: str, *, minimum: float | None = None) -> float:
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Config key '{key}' must be a number")
    number = float(value)
    if minimum is not None and number < minimum:
        raise ValueError(f"Config key '{key}' must be >= {minimum}")
    return number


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


def bind_run_output_dir(
    config: AnalysisConfig,
    *,
    timestamp: str | None = None,
) -> AnalysisConfig:
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-analysis-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        analysis_output=run_dir / config.analysis_output.name,
        run_log=run_dir / config.run_log.name,
    )


def load_analysis_config(path: Path) -> AnalysisConfig:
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
    return AnalysisConfig(
        real_docs=_resolve_path(config_dir, _require_str(raw, "real_docs")),
        synthetic=_resolve_path(config_dir, _require_str(raw, "synthetic")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        analysis_output=_require_basename(raw, "analysis_output"),
        run_log=_require_basename(raw, "run_log"),
        embedding_model=_require_str(raw, "embedding_model"),
        device=_require_str(raw, "device"),
        remove_outliers=_require_bool(raw, "remove_outliers"),
        outlier_z=_require_float(raw, "outlier_z", minimum=0.0),
    )
