"""Load and validate WebR synthesis configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "author": "author.md",
    "wi_all": "wi_all.md",
    "wi_part": "wi_part.md",
    "wr_all": "wr_all.md",
    "wr_part": "wr_part.md",
    "wi_response": "wi_response.md",
    "wr_refine": "wr_refine.md",
}

REQUIRED_KEYS = (
    "web_docs",
    "output_dir",
    "it_output",
    "run_log",
    "prompt_author",
    "prompt_wi_all",
    "prompt_wi_part",
    "prompt_wr_all",
    "prompt_wr_part",
    "prompt_wi_response",
    "prompt_wr_refine",
    "section_method",
    "minhash_threshold",
    "minhash_num_perm",
    "save_num",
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
SECTION_METHODS = ("uniform", "gaussian")


@dataclass(frozen=True)
class PipelineConfig:
    web_docs: Path
    output_dir: Path
    it_output: Path
    run_log: Path
    prompt_author: str
    prompt_author_path: Path
    prompt_wi_all: str
    prompt_wi_all_path: Path
    prompt_wi_part: str
    prompt_wi_part_path: Path
    prompt_wr_all: str
    prompt_wr_all_path: Path
    prompt_wr_part: str
    prompt_wr_part_path: Path
    prompt_wi_response: str
    prompt_wi_response_path: Path
    prompt_wr_refine: str
    prompt_wr_refine_path: Path
    section_method: str
    minhash_threshold: float
    minhash_num_perm: int
    save_num: int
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
        it_output=run_dir / config.it_output.name,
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
    section_method = _require_str(raw, "section_method").lower()
    if section_method not in SECTION_METHODS:
        raise ValueError(
            "Config key 'section_method' must be one of: "
            + ", ".join(SECTION_METHODS)
        )

    prompt_author = _require_str(raw, "prompt_author")
    prompt_wi_all = _require_str(raw, "prompt_wi_all")
    prompt_wi_part = _require_str(raw, "prompt_wi_part")
    prompt_wr_all = _require_str(raw, "prompt_wr_all")
    prompt_wr_part = _require_str(raw, "prompt_wr_part")
    prompt_wi_response = _require_str(raw, "prompt_wi_response")
    prompt_wr_refine = _require_str(raw, "prompt_wr_refine")

    threshold = _require_float(raw, "minhash_threshold")
    if not 0.0 < threshold <= 1.0:
        raise ValueError("Config key 'minhash_threshold' must be in (0, 1]")

    return PipelineConfig(
        web_docs=_resolve_path(config_dir, _require_str(raw, "web_docs")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        it_output=_require_basename(raw, "it_output"),
        run_log=_require_basename(raw, "run_log"),
        prompt_author=prompt_author,
        prompt_author_path=_resolve_prompt(prompt_author),
        prompt_wi_all=prompt_wi_all,
        prompt_wi_all_path=_resolve_prompt(prompt_wi_all),
        prompt_wi_part=prompt_wi_part,
        prompt_wi_part_path=_resolve_prompt(prompt_wi_part),
        prompt_wr_all=prompt_wr_all,
        prompt_wr_all_path=_resolve_prompt(prompt_wr_all),
        prompt_wr_part=prompt_wr_part,
        prompt_wr_part_path=_resolve_prompt(prompt_wr_part),
        prompt_wi_response=prompt_wi_response,
        prompt_wi_response_path=_resolve_prompt(prompt_wi_response),
        prompt_wr_refine=prompt_wr_refine,
        prompt_wr_refine_path=_resolve_prompt(prompt_wr_refine),
        section_method=section_method,
        minhash_threshold=threshold,
        minhash_num_perm=_require_int(raw, "minhash_num_perm", minimum=1),
        save_num=_require_int(raw, "save_num", minimum=1),
        model=_require_str(raw, "model"),
        temperature=_require_float(raw, "temperature"),
        top_p=_require_float(raw, "top_p"),
        max_tokens=_require_int(raw, "max_tokens", minimum=1),
        reasoning=_parse_reasoning(raw),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=_parse_random_seed(raw),
    )
