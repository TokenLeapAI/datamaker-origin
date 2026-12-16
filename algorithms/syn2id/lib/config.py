"""Load and validate domain-specific generative retrieval synthesis config."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "keywords": "keywords.md",
    "query_generation": "query_generation.md",
    "constraints_query": "constraints_query.md",
    "preference_qa": "preference_qa.md",
}

REQUIRED_KEYS = (
    "corpus",
    "output_dir",
    "identifiers_output",
    "sft_output",
    "preference_output",
    "run_log",
    "prompt_keywords",
    "prompt_query_generation",
    "prompt_constraints_query",
    "prompt_preference_qa",
    "chunk_size",
    "mc",
    "ms",
    "mi",
    "max_sentences_per_chunk",
    "preference_queries_per_chunk",
    "top_k_negatives",
    "model",
    "temperature",
    "max_tokens",
    "reasoning",
    "workers",
    "random_seed",
)

ALLOWED_KEYS = REQUIRED_KEYS

REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


@dataclass(frozen=True)
class PipelineConfig:
    corpus: Path
    output_dir: Path
    identifiers_output: Path
    sft_output: Path
    preference_output: Path
    run_log: Path
    prompt_keywords: str
    prompt_keywords_path: Path
    prompt_query_generation: str
    prompt_query_generation_path: Path
    prompt_constraints_query: str
    prompt_constraints_query_path: Path
    prompt_preference_qa: str
    prompt_preference_qa_path: Path
    chunk_size: int
    mc: int
    ms: int
    mi: int
    max_sentences_per_chunk: int
    preference_queries_per_chunk: int
    top_k_negatives: int
    model: str
    temperature: float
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
        identifiers_output=run_dir / config.identifiers_output.name,
        sft_output=run_dir / config.sft_output.name,
        preference_output=run_dir / config.preference_output.name,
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
    prompt_kw = _require_str(raw, "prompt_keywords")
    prompt_qg = _require_str(raw, "prompt_query_generation")
    prompt_cq = _require_str(raw, "prompt_constraints_query")
    prompt_pq = _require_str(raw, "prompt_preference_qa")

    return PipelineConfig(
        corpus=_resolve_path(config_dir, _require_str(raw, "corpus")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        identifiers_output=_require_basename(raw, "identifiers_output"),
        sft_output=_require_basename(raw, "sft_output"),
        preference_output=_require_basename(raw, "preference_output"),
        run_log=_require_basename(raw, "run_log"),
        prompt_keywords=prompt_kw,
        prompt_keywords_path=_resolve_prompt(prompt_kw),
        prompt_query_generation=prompt_qg,
        prompt_query_generation_path=_resolve_prompt(prompt_qg),
        prompt_constraints_query=prompt_cq,
        prompt_constraints_query_path=_resolve_prompt(prompt_cq),
        prompt_preference_qa=prompt_pq,
        prompt_preference_qa_path=_resolve_prompt(prompt_pq),
        chunk_size=_require_int(raw, "chunk_size", minimum=1),
        mc=_require_int(raw, "mc", minimum=1),
        ms=_require_int(raw, "ms", minimum=1),
        mi=_require_int(raw, "mi", minimum=1),
        max_sentences_per_chunk=_require_int(raw, "max_sentences_per_chunk", minimum=1),
        preference_queries_per_chunk=_require_int(
            raw, "preference_queries_per_chunk", minimum=1
        ),
        top_k_negatives=_require_int(raw, "top_k_negatives", minimum=1),
        model=_require_str(raw, "model"),
        temperature=_require_float(raw, "temperature"),
        max_tokens=_require_int(raw, "max_tokens", minimum=1),
        reasoning=_parse_reasoning(raw),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=_parse_random_seed(raw),
    )
