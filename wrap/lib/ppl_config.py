"""Load and validate WRAP Pile-perplexity eval configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

REQUIRED_KEYS = (
    "pile_val",
    "output_dir",
    "perplexity_output",
    "run_log",
    "model_name",
    "max_length",
    "stride",
    "device",
)

ALLOWED_KEYS = REQUIRED_KEYS


@dataclass(frozen=True)
class PplConfig:
    pile_val: Path
    output_dir: Path
    perplexity_output: Path
    run_log: Path
    model_name: str
    max_length: int
    stride: int
    device: str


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
    config: PplConfig,
    *,
    timestamp: str | None = None,
) -> PplConfig:
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-ppl-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        perplexity_output=run_dir / config.perplexity_output.name,
        run_log=run_dir / config.run_log.name,
    )


def load_ppl_config(path: Path) -> PplConfig:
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
    max_length = _require_int(raw, "max_length", minimum=2)
    stride = _require_int(raw, "stride", minimum=1)
    if stride > max_length:
        raise ValueError("stride cannot exceed max_length")

    return PplConfig(
        pile_val=_resolve_path(config_dir, _require_str(raw, "pile_val")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        perplexity_output=_require_basename(raw, "perplexity_output"),
        run_log=_require_basename(raw, "run_log"),
        model_name=_require_str(raw, "model_name"),
        max_length=max_length,
        stride=stride,
        device=_require_str(raw, "device"),
    )
