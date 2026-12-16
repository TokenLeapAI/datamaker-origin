"""Load and validate MGA reformulation configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "genre_audience": "genre_audience.md",
    "reformulate_base": "reformulate_base.md",
    "reformulate_strict": "reformulate_strict.md",
    "reformulate_relaxed": "reformulate_relaxed.md",
    "limited_consistency": "limited_consistency.md",
}

REFORMULATE_PROMPTS = (
    "reformulate_base",
    "reformulate_strict",
    "reformulate_relaxed",
)

REQUIRED_KEYS = (
    "documents",
    "output_dir",
    "corpus_output",
    "rejected_output",
    "pairs_output",
    "run_log",
    "prompt_genre_audience",
    "prompt_reformulate",
    "prompt_judge",
    "pairs_per_document",
    "min_consistency_score",
    "min_keyword_coverage",
    "min_cleaned_chars",
    "max_source_chars",
    "high_freq_min_docs",
    "high_freq_min_fraction",
    "high_freq_min_chars",
    "model",
    "genre_temperature",
    "reformulate_temperature",
    "judge_temperature",
    "genre_max_tokens",
    "reformulate_max_tokens",
    "judge_max_tokens",
    "reasoning",
    "workers",
)

ALLOWED_KEYS = REQUIRED_KEYS

REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


@dataclass(frozen=True)
class MgaConfig:
    documents: Path
    output_dir: Path
    corpus_output: Path
    rejected_output: Path
    pairs_output: Path
    run_log: Path
    prompt_genre_audience: str
    prompt_genre_audience_path: Path
    prompt_reformulate: str
    prompt_reformulate_path: Path
    prompt_judge: str
    prompt_judge_path: Path
    pairs_per_document: int
    min_consistency_score: int
    min_keyword_coverage: float
    min_cleaned_chars: int
    max_source_chars: int
    high_freq_min_docs: int
    high_freq_min_fraction: float
    high_freq_min_chars: int
    model: str
    genre_temperature: float
    reformulate_temperature: float
    judge_temperature: float
    genre_max_tokens: int
    reformulate_max_tokens: int
    judge_max_tokens: int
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
    config: MgaConfig,
    *,
    timestamp: str | None = None,
) -> MgaConfig:
    """Create ``output_dir/run-<timestamp>/`` and point output paths inside it."""
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        corpus_output=run_dir / config.corpus_output.name,
        rejected_output=run_dir / config.rejected_output.name,
        pairs_output=run_dir / config.pairs_output.name,
        run_log=run_dir / config.run_log.name,
    )


def load_config(path: Path) -> MgaConfig:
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
    prompt_genre = _require_str(raw, "prompt_genre_audience")
    if prompt_genre != "genre_audience":
        raise ValueError("Config key 'prompt_genre_audience' must be 'genre_audience'")
    prompt_reform = _require_str(raw, "prompt_reformulate")
    if prompt_reform not in REFORMULATE_PROMPTS:
        raise ValueError(
            "Config key 'prompt_reformulate' must be one of "
            f"{REFORMULATE_PROMPTS}"
        )
    prompt_judge = _require_str(raw, "prompt_judge")
    if prompt_judge != "limited_consistency":
        raise ValueError("Config key 'prompt_judge' must be 'limited_consistency'")

    min_score = _require_int(raw, "min_consistency_score", minimum=1)
    if min_score > 5:
        raise ValueError("Config key 'min_consistency_score' must be <= 5")
    coverage = _require_float(raw, "min_keyword_coverage")
    if not 0.0 <= coverage <= 1.0:
        raise ValueError("Config key 'min_keyword_coverage' must be in [0.0, 1.0]")
    high_freq_fraction = _require_float(raw, "high_freq_min_fraction")
    if not 0.0 < high_freq_fraction <= 1.0:
        raise ValueError("Config key 'high_freq_min_fraction' must be in (0.0, 1.0]")

    return MgaConfig(
        documents=_resolve_path(config_dir, _require_str(raw, "documents")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        corpus_output=_require_basename(raw, "corpus_output"),
        rejected_output=_require_basename(raw, "rejected_output"),
        pairs_output=_require_basename(raw, "pairs_output"),
        run_log=_require_basename(raw, "run_log"),
        prompt_genre_audience=prompt_genre,
        prompt_genre_audience_path=_resolve_prompt(prompt_genre),
        prompt_reformulate=prompt_reform,
        prompt_reformulate_path=_resolve_prompt(prompt_reform),
        prompt_judge=prompt_judge,
        prompt_judge_path=_resolve_prompt(prompt_judge),
        pairs_per_document=_require_int(raw, "pairs_per_document", minimum=1),
        min_consistency_score=min_score,
        min_keyword_coverage=coverage,
        min_cleaned_chars=_require_int(raw, "min_cleaned_chars", minimum=1),
        max_source_chars=_require_int(raw, "max_source_chars", minimum=1),
        high_freq_min_docs=_require_int(raw, "high_freq_min_docs", minimum=2),
        high_freq_min_fraction=high_freq_fraction,
        high_freq_min_chars=_require_int(raw, "high_freq_min_chars", minimum=1),
        model=_require_str(raw, "model"),
        genre_temperature=_require_float(raw, "genre_temperature"),
        reformulate_temperature=_require_float(raw, "reformulate_temperature"),
        judge_temperature=_require_float(raw, "judge_temperature"),
        genre_max_tokens=_require_int(raw, "genre_max_tokens", minimum=1),
        reformulate_max_tokens=_require_int(raw, "reformulate_max_tokens", minimum=1),
        judge_max_tokens=_require_int(raw, "judge_max_tokens", minimum=1),
        reasoning=_require_reasoning(raw, "reasoning"),
        workers=_require_int(raw, "workers", minimum=1),
    )
