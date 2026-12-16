"""Load and validate WRAP configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

KNOWN_STYLES: dict[str, str] = {
    "easy": "easy.md",
    "medium": "medium.md",
    "hard": "hard.md",
    "qa": "qa.md",
}

REQUIRED_KEYS = (
    "web_docs",
    "output_dir",
    "synthetic_output",
    "mixture_output",
    "run_log",
    "styles",
    "styles_per_doc",
    "max_input_tokens",
    "real_mix_ratio",
    "synthetic_mix_ratio",
    "model",
    "temperature",
    "max_tokens",
    "reasoning",
    "workers",
)

ALLOWED_KEYS = REQUIRED_KEYS

REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


@dataclass(frozen=True)
class WrapConfig:
    web_docs: Path
    output_dir: Path
    synthetic_output: Path
    mixture_output: Path
    run_log: Path
    styles: list[str]
    styles_per_doc: int
    style_prompt_paths: dict[str, Path]
    max_input_tokens: int
    real_mix_ratio: float
    synthetic_mix_ratio: float
    model: str
    temperature: float
    max_tokens: int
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
        raise ValueError(
            f"Config key '{key}' string must be one of {REASONING_EFFORTS}"
        )
    if isinstance(value, dict):
        return value
    raise ValueError(f"Config key '{key}' has unsupported reasoning type")


def _resolve_path(config_dir: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = (config_dir / path).resolve()
    return path


def _require_basename(raw: dict[str, Any], key: str) -> Path:
    """Require a non-empty filename (path components are stripped to the name)."""
    value = _require_str(raw, key)
    name = Path(value).name
    if not name or name in {".", ".."}:
        raise ValueError(f"Config key '{key}' must be a non-empty filename")
    return Path(name)


def _require_styles(data: dict[str, Any], key: str) -> list[str]:
    value = data[key]
    if not isinstance(value, list) or not value:
        raise ValueError(f"Config key '{key}' must be a non-empty list")
    styles: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Config key '{key}' entries must be non-empty strings")
        name = item.strip()
        if name not in KNOWN_STYLES:
            raise ValueError(f"Unknown style '{name}'. Known: {sorted(KNOWN_STYLES)}")
        styles.append(name)
    return styles


def bind_run_output_dir(
    config: WrapConfig,
    *,
    timestamp: str | None = None,
) -> WrapConfig:
    """Create ``output_dir/run-<timestamp>/`` and point output paths inside it."""
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        synthetic_output=run_dir / config.synthetic_output.name,
        mixture_output=run_dir / config.mixture_output.name,
        run_log=run_dir / config.run_log.name,
    )


def load_config(path: Path) -> WrapConfig:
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
    styles = _require_styles(raw, "styles")
    styles_per_doc = _require_int(raw, "styles_per_doc", minimum=1)
    if styles_per_doc > len(styles):
        raise ValueError("styles_per_doc cannot exceed the number of configured styles")

    real_mix_ratio = _require_float(raw, "real_mix_ratio")
    synthetic_mix_ratio = _require_float(raw, "synthetic_mix_ratio")
    if real_mix_ratio < 0 or synthetic_mix_ratio < 0:
        raise ValueError("Mix ratios must be non-negative")
    if abs((real_mix_ratio + synthetic_mix_ratio) - 1.0) > 1e-6:
        raise ValueError("real_mix_ratio + synthetic_mix_ratio must equal 1.0")

    style_prompt_paths = {name: _PROMPTS_DIR / KNOWN_STYLES[name] for name in styles}

    return WrapConfig(
        web_docs=_resolve_path(config_dir, _require_str(raw, "web_docs")),
        # Parent of per-run dirs; bind_run_output_dir() creates run-<ts>/ under this.
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        synthetic_output=_require_basename(raw, "synthetic_output"),
        mixture_output=_require_basename(raw, "mixture_output"),
        run_log=_require_basename(raw, "run_log"),
        styles=styles,
        styles_per_doc=styles_per_doc,
        style_prompt_paths=style_prompt_paths,
        max_input_tokens=_require_int(raw, "max_input_tokens", minimum=1),
        real_mix_ratio=real_mix_ratio,
        synthetic_mix_ratio=synthetic_mix_ratio,
        model=_require_str(raw, "model"),
        temperature=_require_float(raw, "temperature"),
        max_tokens=_require_int(raw, "max_tokens", minimum=1),
        reasoning=_require_reasoning(raw, "reasoning"),
        workers=_require_int(raw, "workers", minimum=1),
    )
