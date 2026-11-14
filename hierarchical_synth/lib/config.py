"""Load and validate hierarchical_synth configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

DIVERSE_PROMPT_NAMES = (
    "diverse_temporal",
    "diverse_character",
    "diverse_complex",
    "diverse_theme",
    "diverse_compare",
    "diverse_cause_effect",
    "diverse_hypothetical",
    "diverse_interpretation",
    "diverse_detail_oriented",
    "diverse_perspectives",
)

PROMPT_TEMPLATES: dict[str, str] = {
    "summarize": "summarize.md",
    "hierarchy_aware": "hierarchy_aware.md",
    "specific_detail": "specific_detail.md",
    "multi_hop": "multi_hop.md",
    **{name: f"{name}.md" for name in DIVERSE_PROMPT_NAMES},
}

REQUIRED_KEYS = (
    "documents",
    "output_dir",
    "per_doc_output",
    "conversations_output",
    "run_log",
    "small_chunk_tokens",
    "medium_chunk_tokens",
    "summary_word_limit_small",
    "summary_word_limit_medium",
    "summary_word_limit_global",
    "n_hierarchical_questions",
    "n_diverse_questions",
    "n1",
    "n2",
    "n3",
    "revisit_prob",
    "multi_hop_prob",
    "model",
    "temperature",
    "max_tokens",
    "reasoning",
    "workers",
    "seed",
)

ALLOWED_KEYS = REQUIRED_KEYS

REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


@dataclass(frozen=True)
class HierarchicalSynthConfig:
    documents: Path
    output_dir: Path
    per_doc_output: Path
    conversations_output: Path
    run_log: Path
    small_chunk_tokens: int
    medium_chunk_tokens: int
    summary_word_limit_small: int
    summary_word_limit_medium: int
    summary_word_limit_global: int
    n_hierarchical_questions: int
    n_diverse_questions: int
    n1: int
    n2: int
    n3: int
    revisit_prob: float
    multi_hop_prob: float
    model: str
    temperature: float
    max_tokens: int
    reasoning: bool | str | int | dict[str, Any] | None
    workers: int
    seed: int
    prompt_paths: dict[str, Path]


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


def _require_float(data: dict[str, Any], key: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Config key '{key}' must be a number")
    number = float(value)
    if minimum is not None and number < minimum:
        raise ValueError(f"Config key '{key}' must be >= {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"Config key '{key}' must be <= {maximum}")
    return number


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
    value = _require_str(raw, key)
    name = Path(value).name
    if not name or name in {".", ".."}:
        raise ValueError(f"Config key '{key}' must be a non-empty filename")
    return Path(name)


def bind_run_output_dir(
    config: HierarchicalSynthConfig,
    *,
    timestamp: str | None = None,
) -> HierarchicalSynthConfig:
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        per_doc_output=run_dir / config.per_doc_output.name,
        conversations_output=run_dir / config.conversations_output.name,
        run_log=run_dir / config.run_log.name,
    )


def load_config(path: Path) -> HierarchicalSynthConfig:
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
    small = _require_int(raw, "small_chunk_tokens", minimum=1)
    medium = _require_int(raw, "medium_chunk_tokens", minimum=1)
    if medium < small:
        raise ValueError("medium_chunk_tokens must be >= small_chunk_tokens")

    prompt_paths = {name: _PROMPTS_DIR / filename for name, filename in PROMPT_TEMPLATES.items()}
    for name, prompt_path in prompt_paths.items():
        if not prompt_path.exists():
            raise ValueError(f"Missing prompt template for '{name}': {prompt_path}")

    return HierarchicalSynthConfig(
        documents=_resolve_path(config_dir, _require_str(raw, "documents")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        per_doc_output=_require_basename(raw, "per_doc_output"),
        conversations_output=_require_basename(raw, "conversations_output"),
        run_log=_require_basename(raw, "run_log"),
        small_chunk_tokens=small,
        medium_chunk_tokens=medium,
        summary_word_limit_small=_require_int(raw, "summary_word_limit_small", minimum=1),
        summary_word_limit_medium=_require_int(raw, "summary_word_limit_medium", minimum=1),
        summary_word_limit_global=_require_int(raw, "summary_word_limit_global", minimum=1),
        n_hierarchical_questions=_require_int(raw, "n_hierarchical_questions", minimum=0),
        n_diverse_questions=_require_int(raw, "n_diverse_questions", minimum=0),
        n1=_require_int(raw, "n1", minimum=0),
        n2=_require_int(raw, "n2", minimum=0),
        n3=_require_int(raw, "n3", minimum=0),
        revisit_prob=_require_float(raw, "revisit_prob", minimum=0.0, maximum=1.0),
        multi_hop_prob=_require_float(raw, "multi_hop_prob", minimum=0.0, maximum=1.0),
        model=_require_str(raw, "model"),
        temperature=_require_float(raw, "temperature"),
        max_tokens=_require_int(raw, "max_tokens", minimum=1),
        reasoning=_require_reasoning(raw, "reasoning"),
        workers=_require_int(raw, "workers", minimum=1),
        seed=_require_int(raw, "seed", minimum=0),
        prompt_paths=prompt_paths,
    )
