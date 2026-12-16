"""Load and validate Synthetic Mixed Training configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "qa_pair_generation": "qa_pair_generation.md",
    "qa_response": "qa_response.md",
    "ar_strategies": "ar_strategies.md",
    "focal_rewrite_ar": "focal_rewrite_ar.md",
}

REQUIRED_KEYS = (
    "seed_data",
    "replay_data",
    "qa_pairs_output",
    "qa_responses_output",
    "strategies_output",
    "focal_docs_output",
    "output",
    "run_log",
    "prompt_qa_pair_generation",
    "prompt_qa_response",
    "prompt_ar_strategies",
    "prompt_focal_rewrite_ar",
    "qa_pairs_per_doc",
    "strategies_per_doc",
    "focal_docs_per_source",
    "replay_ratio",
    "pack_sequences",
    "sequence_length_chars",
    "eod_delimiter",
    "model",
    "qa_temperature",
    "qa_top_p",
    "qa_max_tokens",
    "doc_temperature",
    "doc_top_p",
    "doc_max_tokens",
    "reasoning",
    "workers",
    "random_seed",
)

ALLOWED_KEYS = REQUIRED_KEYS

REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


@dataclass(frozen=True)
class SyntheticMixedTrainingConfig:
    seed_data: Path
    replay_data: Path
    qa_pairs_output: Path
    qa_responses_output: Path
    strategies_output: Path
    focal_docs_output: Path
    output: Path
    run_log: Path
    prompt_qa_pair_generation: str
    prompt_qa_pair_generation_path: Path
    prompt_qa_response: str
    prompt_qa_response_path: Path
    prompt_ar_strategies: str
    prompt_ar_strategies_path: Path
    prompt_focal_rewrite_ar: str
    prompt_focal_rewrite_ar_path: Path
    qa_pairs_per_doc: int
    strategies_per_doc: int
    focal_docs_per_source: int
    replay_ratio: float
    pack_sequences: bool
    sequence_length_chars: int
    eod_delimiter: str
    model: str
    qa_temperature: float
    qa_top_p: float
    qa_max_tokens: int
    doc_temperature: float
    doc_top_p: float
    doc_max_tokens: int
    reasoning: bool | str | int | dict[str, Any] | None
    workers: int
    random_seed: int | None


def _load_yaml_mapping(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a YAML mapping: {config_path}")
    return raw


def _validate_keys(raw: dict[str, Any]) -> None:
    missing = [key for key in REQUIRED_KEYS if key not in raw]
    if missing:
        raise ValueError(f"Missing required config key(s): {', '.join(missing)}")
    extra = [key for key in raw if key not in ALLOWED_KEYS]
    if extra:
        raise ValueError(f"Unknown config key(s): {', '.join(extra)}")


def _require_str(raw: dict[str, Any], key: str) -> str:
    value = raw[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Config key '{key}' must be a non-empty string")
    return value.strip()


def _require_int(raw: dict[str, Any], key: str, *, minimum: int | None = None) -> int:
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Config key '{key}' must be an int")
    if minimum is not None and value < minimum:
        raise ValueError(f"Config key '{key}' must be >= {minimum}")
    return value


def _require_float(
    raw: dict[str, Any],
    key: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Config key '{key}' must be a number")
    number = float(value)
    if minimum is not None and number < minimum:
        raise ValueError(f"Config key '{key}' must be >= {minimum}")
    if maximum is not None and number > maximum:
        raise ValueError(f"Config key '{key}' must be <= {maximum}")
    return number


def _require_bool(raw: dict[str, Any], key: str) -> bool:
    value = raw[key]
    if not isinstance(value, bool):
        raise ValueError(f"Config key '{key}' must be a bool")
    return value


def _require_optional_int(raw: dict[str, Any], key: str) -> int | None:
    value = raw[key]
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Config key '{key}' must be an int or null")
    return value


def _require_reasoning(raw: dict[str, Any], key: str) -> bool | str | int | dict[str, Any] | None:
    value = raw[key]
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
    if path.is_absolute():
        return path
    return (config_dir / path).resolve()


def _resolve_prompt(name: str) -> Path:
    if name not in PROMPT_TEMPLATES:
        raise ValueError(
            f"Unknown prompt name '{name}'. Expected one of: "
            f"{', '.join(sorted(PROMPT_TEMPLATES))}"
        )
    path = _PROMPTS_DIR / PROMPT_TEMPLATES[name]
    if not path.exists():
        raise FileNotFoundError(f"Prompt template file not found: {path}")
    return path


def load_config(config_path: Path) -> SyntheticMixedTrainingConfig:
    config_path = config_path.resolve()
    raw = _load_yaml_mapping(config_path)
    _validate_keys(raw)
    config_dir = config_path.parent

    prompt_qa_pair = _require_str(raw, "prompt_qa_pair_generation")
    prompt_qa_response = _require_str(raw, "prompt_qa_response")
    prompt_ar = _require_str(raw, "prompt_ar_strategies")
    prompt_focal = _require_str(raw, "prompt_focal_rewrite_ar")

    return SyntheticMixedTrainingConfig(
        seed_data=_resolve_path(config_dir, _require_str(raw, "seed_data")),
        replay_data=_resolve_path(config_dir, _require_str(raw, "replay_data")),
        qa_pairs_output=_resolve_path(config_dir, _require_str(raw, "qa_pairs_output")),
        qa_responses_output=_resolve_path(
            config_dir, _require_str(raw, "qa_responses_output")
        ),
        strategies_output=_resolve_path(config_dir, _require_str(raw, "strategies_output")),
        focal_docs_output=_resolve_path(config_dir, _require_str(raw, "focal_docs_output")),
        output=_resolve_path(config_dir, _require_str(raw, "output")),
        run_log=_resolve_path(config_dir, _require_str(raw, "run_log")),
        prompt_qa_pair_generation=prompt_qa_pair,
        prompt_qa_pair_generation_path=_resolve_prompt(prompt_qa_pair),
        prompt_qa_response=prompt_qa_response,
        prompt_qa_response_path=_resolve_prompt(prompt_qa_response),
        prompt_ar_strategies=prompt_ar,
        prompt_ar_strategies_path=_resolve_prompt(prompt_ar),
        prompt_focal_rewrite_ar=prompt_focal,
        prompt_focal_rewrite_ar_path=_resolve_prompt(prompt_focal),
        qa_pairs_per_doc=_require_int(raw, "qa_pairs_per_doc", minimum=1),
        strategies_per_doc=_require_int(raw, "strategies_per_doc", minimum=1),
        focal_docs_per_source=_require_int(raw, "focal_docs_per_source", minimum=1),
        replay_ratio=_require_float(raw, "replay_ratio", minimum=0.0, maximum=0.99),
        pack_sequences=_require_bool(raw, "pack_sequences"),
        sequence_length_chars=_require_int(raw, "sequence_length_chars", minimum=1),
        eod_delimiter=_require_str(raw, "eod_delimiter"),
        model=_require_str(raw, "model"),
        qa_temperature=_require_float(raw, "qa_temperature"),
        qa_top_p=_require_float(raw, "qa_top_p", minimum=0.0, maximum=1.0),
        qa_max_tokens=_require_int(raw, "qa_max_tokens", minimum=1),
        doc_temperature=_require_float(raw, "doc_temperature"),
        doc_top_p=_require_float(raw, "doc_top_p", minimum=0.0, maximum=1.0),
        doc_max_tokens=_require_int(raw, "doc_max_tokens", minimum=1),
        reasoning=_require_reasoning(raw, "reasoning"),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=_require_optional_int(raw, "random_seed"),
    )
