"""Load and validate Synthetic Data RL configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "domain_keyword": "domain_keyword.md",
    "synonyms": "synonyms.md",
    "pattern_summary": "pattern_summary.md",
    "generate_sample": "generate_sample.md",
    "make_harder": "make_harder.md",
    "make_easier": "make_easier.md",
}

REQUIRED_KEYS = (
    "task_definition",
    "demo_examples",
    "passages_dir",
    "output_dir",
    "output",
    "run_log",
    "prompt_domain_keyword",
    "prompt_synonyms",
    "prompt_pattern_summary",
    "prompt_generate_sample",
    "prompt_make_harder",
    "prompt_make_easier",
    "num_initial",
    "num_selected",
    "scoring_samples",
    "majority_votes",
    "passage_top_k",
    "instructor_model",
    "base_model",
    "instructor_temperature",
    "base_classify_temperature",
    "base_score_temperature",
    "max_tokens",
    "top_p",
    "reasoning",
    "workers",
    "random_seed",
)

ALLOWED_KEYS = REQUIRED_KEYS

REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


@dataclass(frozen=True)
class SyntheticDataRLConfig:
    task_definition: Path
    demo_examples: Path | None
    passages_dir: Path
    output_dir: Path
    output: Path
    run_log: Path
    prompt_domain_keyword: str
    prompt_domain_keyword_path: Path
    prompt_synonyms: str
    prompt_synonyms_path: Path
    prompt_pattern_summary: str
    prompt_pattern_summary_path: Path
    prompt_generate_sample: str
    prompt_generate_sample_path: Path
    prompt_make_harder: str
    prompt_make_harder_path: Path
    prompt_make_easier: str
    prompt_make_easier_path: Path
    num_initial: int
    num_selected: int
    scoring_samples: int
    majority_votes: int
    passage_top_k: int
    instructor_model: str
    base_model: str
    instructor_temperature: float
    base_classify_temperature: float
    base_score_temperature: float
    max_tokens: int
    top_p: float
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


def _validate_keys(
    raw: dict[str, Any],
    *,
    required: tuple[str, ...],
    allowed: tuple[str, ...],
) -> None:
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"Missing required config key(s): {', '.join(missing)}")
    extra = [key for key in raw if key not in allowed]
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
        raise ValueError(f"Config key '{key}' must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"Config key '{key}' must be >= {minimum}")
    return value


def _require_float(raw: dict[str, Any], key: str) -> float:
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Config key '{key}' must be a number")
    return float(value)


def _resolve_path(config_dir: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = (config_dir / path).resolve()
    return path


def _resolve_optional_path(config_dir: Path, value: Any) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("Config key 'demo_examples' must be a string path or null")
    cleaned = value.strip()
    if not cleaned or cleaned.lower() in {"null", "none", ""}:
        return None
    return _resolve_path(config_dir, cleaned)


def _resolve_prompt(name: str) -> Path:
    if name not in PROMPT_TEMPLATES:
        known = ", ".join(sorted(PROMPT_TEMPLATES))
        raise ValueError(f"Unknown prompt name '{name}'. Known: {known}")
    path = _PROMPTS_DIR / PROMPT_TEMPLATES[name]
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path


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


def _require_basename(raw: dict[str, Any], key: str) -> Path:
    """Require a non-empty filename (path components are stripped to the name)."""
    value = _require_str(raw, key)
    name = Path(value).name
    if not name or name in {".", ".."}:
        raise ValueError(f"Config key '{key}' must be a non-empty filename")
    return Path(name)


def bind_run_output_dir(
    config: SyntheticDataRLConfig,
    *,
    timestamp: str | None = None,
) -> SyntheticDataRLConfig:
    """Create ``output_dir/run-<timestamp>/`` and point output paths inside it."""
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        output=run_dir / config.output.name,
        run_log=run_dir / config.run_log.name,
    )


def load_config(config_path: Path) -> SyntheticDataRLConfig:
    config_path = config_path.resolve()
    raw = _load_yaml_mapping(config_path)
    _validate_keys(raw, required=REQUIRED_KEYS, allowed=ALLOWED_KEYS)
    config_dir = config_path.parent

    prompt_domain = _require_str(raw, "prompt_domain_keyword")
    prompt_syn = _require_str(raw, "prompt_synonyms")
    prompt_pattern = _require_str(raw, "prompt_pattern_summary")
    prompt_gen = _require_str(raw, "prompt_generate_sample")
    prompt_hard = _require_str(raw, "prompt_make_harder")
    prompt_easy = _require_str(raw, "prompt_make_easier")

    return SyntheticDataRLConfig(
        task_definition=_resolve_path(config_dir, _require_str(raw, "task_definition")),
        demo_examples=_resolve_optional_path(config_dir, raw["demo_examples"]),
        passages_dir=_resolve_path(config_dir, _require_str(raw, "passages_dir")),
        # Parent of per-run dirs; bind_run_output_dir() creates run-<ts>/ under this.
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        output=_require_basename(raw, "output"),
        run_log=_require_basename(raw, "run_log"),
        prompt_domain_keyword=prompt_domain,
        prompt_domain_keyword_path=_resolve_prompt(prompt_domain),
        prompt_synonyms=prompt_syn,
        prompt_synonyms_path=_resolve_prompt(prompt_syn),
        prompt_pattern_summary=prompt_pattern,
        prompt_pattern_summary_path=_resolve_prompt(prompt_pattern),
        prompt_generate_sample=prompt_gen,
        prompt_generate_sample_path=_resolve_prompt(prompt_gen),
        prompt_make_harder=prompt_hard,
        prompt_make_harder_path=_resolve_prompt(prompt_hard),
        prompt_make_easier=prompt_easy,
        prompt_make_easier_path=_resolve_prompt(prompt_easy),
        num_initial=_require_int(raw, "num_initial", minimum=1),
        num_selected=_require_int(raw, "num_selected", minimum=1),
        scoring_samples=_require_int(raw, "scoring_samples", minimum=1),
        majority_votes=_require_int(raw, "majority_votes", minimum=1),
        passage_top_k=_require_int(raw, "passage_top_k", minimum=1),
        instructor_model=_require_str(raw, "instructor_model"),
        base_model=_require_str(raw, "base_model"),
        instructor_temperature=_require_float(raw, "instructor_temperature"),
        base_classify_temperature=_require_float(raw, "base_classify_temperature"),
        base_score_temperature=_require_float(raw, "base_score_temperature"),
        max_tokens=_require_int(raw, "max_tokens", minimum=1),
        top_p=_require_float(raw, "top_p"),
        reasoning=_parse_reasoning(raw),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=_parse_random_seed(raw),
    )
