"""Load and validate InfoSeek configuration."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES = {
    "planner": "planner.md",
    "browser": "browser.md",
    "quality": "quality.md",
}

REQUIRED_KEYS = (
    "wiki_pages",
    "output_dir",
    "trees_output",
    "qa_output",
    "rejected_output",
    "run_log",
    "prompt_planner",
    "prompt_browser",
    "prompt_quality",
    "max_items",
    "max_iters",
    "min_hops",
    "min_page_chars",
    "page_max_chars",
    "root_titles",
    "model",
    "planner_temperature",
    "browser_temperature",
    "quality_temperature",
    "planner_max_tokens",
    "browser_max_tokens",
    "quality_max_tokens",
    "reasoning",
    "workers",
)

ALLOWED_KEYS = REQUIRED_KEYS
REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


@dataclass(frozen=True)
class InfoseekConfig:
    wiki_pages: Path
    output_dir: Path
    trees_output: Path
    qa_output: Path
    rejected_output: Path
    run_log: Path
    prompt_planner: str
    prompt_planner_path: Path
    prompt_browser: str
    prompt_browser_path: Path
    prompt_quality: str
    prompt_quality_path: Path
    max_items: int
    max_iters: int
    min_hops: int
    min_page_chars: int
    page_max_chars: int
    root_titles: tuple[str, ...] = field(default_factory=tuple)
    model: str = ""
    planner_temperature: float = 0.9
    browser_temperature: float = 0.8
    quality_temperature: float = 0.5
    planner_max_tokens: int = 1024
    browser_max_tokens: int = 2048
    quality_max_tokens: int = 768
    reasoning: bool | str | int | dict[str, Any] | None = None
    workers: int = 1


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


def _require_str_list(data: dict[str, Any], key: str) -> tuple[str, ...]:
    value = data[key]
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"Config key '{key}' must be a list of strings")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Config key '{key}' entries must be non-empty strings")
        out.append(item.strip())
    return tuple(out)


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


def bind_run_output_dir(
    config: InfoseekConfig,
    *,
    timestamp: str | None = None,
) -> InfoseekConfig:
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        trees_output=run_dir / config.trees_output.name,
        qa_output=run_dir / config.qa_output.name,
        rejected_output=run_dir / config.rejected_output.name,
        run_log=run_dir / config.run_log.name,
    )


def load_config(path: Path) -> InfoseekConfig:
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
        ("prompt_planner", "planner"),
        ("prompt_browser", "browser"),
        ("prompt_quality", "quality"),
    ):
        if _require_str(raw, key) != expected:
            raise ValueError(f"Config key '{key}' must be '{expected}'")

    return InfoseekConfig(
        wiki_pages=_resolve_path(config_dir, _require_str(raw, "wiki_pages")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        trees_output=_require_basename(raw, "trees_output"),
        qa_output=_require_basename(raw, "qa_output"),
        rejected_output=_require_basename(raw, "rejected_output"),
        run_log=_require_basename(raw, "run_log"),
        prompt_planner="planner",
        prompt_planner_path=_resolve_prompt("planner"),
        prompt_browser="browser",
        prompt_browser_path=_resolve_prompt("browser"),
        prompt_quality="quality",
        prompt_quality_path=_resolve_prompt("quality"),
        max_items=_require_int(raw, "max_items", minimum=1),
        max_iters=_require_int(raw, "max_iters", minimum=1),
        min_hops=_require_int(raw, "min_hops", minimum=1),
        min_page_chars=_require_int(raw, "min_page_chars", minimum=1),
        page_max_chars=_require_int(raw, "page_max_chars", minimum=64),
        root_titles=_require_str_list(raw, "root_titles"),
        model=_require_str(raw, "model"),
        planner_temperature=_require_float(raw, "planner_temperature"),
        browser_temperature=_require_float(raw, "browser_temperature"),
        quality_temperature=_require_float(raw, "quality_temperature"),
        planner_max_tokens=_require_int(raw, "planner_max_tokens", minimum=1),
        browser_max_tokens=_require_int(raw, "browser_max_tokens", minimum=1),
        quality_max_tokens=_require_int(raw, "quality_max_tokens", minimum=1),
        reasoning=_require_reasoning(raw, "reasoning"),
        workers=_require_int(raw, "workers", minimum=1),
    )
