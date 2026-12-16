"""Load and validate MTR-EVAL configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from lib.config import (  # noqa: PLC2701 — shared YAML helpers
    _parse_random_seed,
    _parse_reasoning,
    _require_float,
    _require_int,
    _require_str,
    _resolve_path,
)

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

EVAL_PROMPT_TEMPLATES: dict[str, str] = {
    "judge_query_evidence": "judge_query_evidence.md",
    "judge_evidence_completeness": "judge_evidence_completeness.md",
    "judge_answer_faithfulness": "judge_answer_faithfulness.md",
    "judge_answer_quality": "judge_answer_quality.md",
}

REQUIRED_KEYS = (
    "samples",
    "eval_output",
    "run_log",
    "prompt_judge_query_evidence",
    "prompt_judge_evidence_completeness",
    "prompt_judge_answer_faithfulness",
    "prompt_judge_answer_quality",
    "sample_size",
    "judge_models",
    "judge_temperature",
    "max_tokens",
    "top_p",
    "reasoning",
    "random_seed",
    "max_llm_retries",
    "max_candidate_docs",
)

ALLOWED_KEYS = REQUIRED_KEYS


@dataclass(frozen=True)
class MtrEvalConfig:
    samples: Path
    eval_output: Path
    run_log: Path
    prompt_judge_query_evidence: str
    prompt_judge_query_evidence_path: Path
    prompt_judge_evidence_completeness: str
    prompt_judge_evidence_completeness_path: Path
    prompt_judge_answer_faithfulness: str
    prompt_judge_answer_faithfulness_path: Path
    prompt_judge_answer_quality: str
    prompt_judge_answer_quality_path: Path
    sample_size: int | None
    judge_models: list[str]
    judge_temperature: float
    max_tokens: int
    top_p: float
    reasoning: bool | str | int | dict[str, Any] | None
    random_seed: int | None
    max_llm_retries: int
    max_candidate_docs: int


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


def _resolve_prompt(name: str) -> Path:
    if name not in EVAL_PROMPT_TEMPLATES:
        known = ", ".join(sorted(EVAL_PROMPT_TEMPLATES))
        raise ValueError(f"Unknown prompt name '{name}'. Known: {known}")
    path = _PROMPTS_DIR / EVAL_PROMPT_TEMPLATES[name]
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path


def _require_str_list(raw: dict[str, Any], key: str) -> list[str]:
    value = raw[key]
    if not isinstance(value, list) or not value:
        raise ValueError(f"Config key '{key}' must be a non-empty list of strings")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Config key '{key}' must contain non-empty strings")
        out.append(item.strip())
    return out


def _parse_sample_size(raw: dict[str, Any]) -> int | None:
    value = raw["sample_size"]
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("Config key 'sample_size' must be an integer or null")
    if value < 1:
        raise ValueError("Config key 'sample_size' must be >= 1 when set")
    return value


def load_eval_config(config_path: Path) -> MtrEvalConfig:
    config_path = config_path.resolve()
    raw = _load_yaml_mapping(config_path)
    _validate_keys(raw)
    config_dir = config_path.parent

    p_qe = _require_str(raw, "prompt_judge_query_evidence")
    p_ec = _require_str(raw, "prompt_judge_evidence_completeness")
    p_af = _require_str(raw, "prompt_judge_answer_faithfulness")
    p_aq = _require_str(raw, "prompt_judge_answer_quality")

    return MtrEvalConfig(
        samples=_resolve_path(config_dir, _require_str(raw, "samples")),
        eval_output=_resolve_path(config_dir, _require_str(raw, "eval_output")),
        run_log=_resolve_path(config_dir, _require_str(raw, "run_log")),
        prompt_judge_query_evidence=p_qe,
        prompt_judge_query_evidence_path=_resolve_prompt(p_qe),
        prompt_judge_evidence_completeness=p_ec,
        prompt_judge_evidence_completeness_path=_resolve_prompt(p_ec),
        prompt_judge_answer_faithfulness=p_af,
        prompt_judge_answer_faithfulness_path=_resolve_prompt(p_af),
        prompt_judge_answer_quality=p_aq,
        prompt_judge_answer_quality_path=_resolve_prompt(p_aq),
        sample_size=_parse_sample_size(raw),
        judge_models=_require_str_list(raw, "judge_models"),
        judge_temperature=_require_float(raw, "judge_temperature"),
        max_tokens=_require_int(raw, "max_tokens", minimum=1),
        top_p=_require_float(raw, "top_p"),
        reasoning=_parse_reasoning(raw),
        random_seed=_parse_random_seed(raw),
        max_llm_retries=_require_int(raw, "max_llm_retries", minimum=1),
        max_candidate_docs=_require_int(raw, "max_candidate_docs", minimum=2),
    )
