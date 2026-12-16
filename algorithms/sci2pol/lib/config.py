"""Load and validate Sci2Pol-Corpus curation configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "coarse_filter": "coarse_filter.md",
    "fine_filter": "fine_filter.md",
    "in_context_polish": "in_context_polish.md",
}

REQUIRED_KEYS = (
    "candidates",
    "expert_refs",
    "output_dir",
    "corpus_output",
    "completion_output",
    "run_log",
    "prompt_coarse_filter",
    "prompt_fine_filter",
    "prompt_in_context_polish",
    "max_citations",
    "max_policy_pages",
    "max_doc_similarity",
    "model",
    "filter_temperature",
    "polish_temperature",
    "filter_max_tokens",
    "polish_max_tokens",
    "reasoning",
    "workers",
    "random_seed",
)

ALLOWED_KEYS = REQUIRED_KEYS

REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


@dataclass(frozen=True)
class Sci2PolConfig:
    candidates: Path
    expert_refs: Path
    output_dir: Path
    corpus_output: Path
    completion_output: Path
    run_log: Path
    prompt_coarse_filter: str
    prompt_coarse_filter_path: Path
    prompt_fine_filter: str
    prompt_fine_filter_path: Path
    prompt_in_context_polish: str
    prompt_in_context_polish_path: Path
    max_citations: int
    max_policy_pages: int
    max_doc_similarity: int
    model: str
    filter_temperature: float
    polish_temperature: float
    filter_max_tokens: int
    polish_max_tokens: int
    reasoning: bool | str | int | dict[str, Any] | None
    workers: int
    random_seed: int | None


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
    config: Sci2PolConfig,
    *,
    timestamp: str | None = None,
) -> Sci2PolConfig:
    """Create ``output_dir/run-<timestamp>/`` and point output paths inside it."""
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        corpus_output=run_dir / config.corpus_output.name,
        completion_output=run_dir / config.completion_output.name,
        run_log=run_dir / config.run_log.name,
    )


def load_config(path: Path) -> Sci2PolConfig:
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

    prompt_coarse = _require_str(raw, "prompt_coarse_filter")
    prompt_fine = _require_str(raw, "prompt_fine_filter")
    prompt_polish = _require_str(raw, "prompt_in_context_polish")

    max_doc_sim = _require_int(raw, "max_doc_similarity", minimum=0)
    if max_doc_sim > 5:
        raise ValueError("Config key 'max_doc_similarity' must be <= 5")

    return Sci2PolConfig(
        candidates=_resolve_path(config_dir, _require_str(raw, "candidates")),
        expert_refs=_resolve_path(config_dir, _require_str(raw, "expert_refs")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        corpus_output=_require_basename(raw, "corpus_output"),
        completion_output=_require_basename(raw, "completion_output"),
        run_log=_require_basename(raw, "run_log"),
        prompt_coarse_filter=prompt_coarse,
        prompt_coarse_filter_path=_resolve_prompt(prompt_coarse),
        prompt_fine_filter=prompt_fine,
        prompt_fine_filter_path=_resolve_prompt(prompt_fine),
        prompt_in_context_polish=prompt_polish,
        prompt_in_context_polish_path=_resolve_prompt(prompt_polish),
        max_citations=_require_int(raw, "max_citations", minimum=0),
        max_policy_pages=_require_int(raw, "max_policy_pages", minimum=1),
        max_doc_similarity=max_doc_sim,
        model=_require_str(raw, "model"),
        filter_temperature=_require_float(raw, "filter_temperature"),
        polish_temperature=_require_float(raw, "polish_temperature"),
        filter_max_tokens=_require_int(raw, "filter_max_tokens", minimum=1),
        polish_max_tokens=_require_int(raw, "polish_max_tokens", minimum=1),
        reasoning=_require_reasoning(raw, "reasoning"),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=_parse_random_seed(raw),
    )
