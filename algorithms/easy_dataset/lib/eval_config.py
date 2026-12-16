"""Load and validate Easy Dataset LLM-as-judge evaluation configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "judge_short_answer": "judge_short_answer.md",
    "judge_open_ended": "judge_open_ended.md",
    "eval_answer": "eval_answer.md",
}

EVAL_MODES = ("judge_only", "answer_and_judge")

REQUIRED_KEYS = (
    "eval_questions",
    "output_dir",
    "run_log",
    "prompt_judge_short_answer",
    "prompt_judge_open_ended",
    "prompt_eval_answer",
    "eval_mode",
    "judge_model",
    "answer_model",
    "judge_pass_threshold",
    "temperature",
    "top_p",
    "max_tokens",
    "reasoning",
    "workers",
    "random_seed",
)

ALLOWED_KEYS = REQUIRED_KEYS

REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")

OUTPUT_FILES = {
    "eval_results": "eval_results.jsonl",
}


@dataclass(frozen=True)
class EvalConfig:
    eval_questions: Path
    output_dir: Path
    run_log: Path
    prompt_judge_short_answer: str
    prompt_judge_short_answer_path: Path
    prompt_judge_open_ended: str
    prompt_judge_open_ended_path: Path
    prompt_eval_answer: str
    prompt_eval_answer_path: Path
    eval_mode: str
    judge_model: str
    answer_model: str
    judge_pass_threshold: float
    temperature: float
    top_p: float
    max_tokens: int
    reasoning: bool | str | int | dict[str, Any] | None
    workers: int
    random_seed: int | None
    output_files: dict[str, Path]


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


def _parse_eval_mode(raw: dict[str, Any]) -> str:
    mode = _require_str(raw, "eval_mode").lower()
    if mode not in EVAL_MODES:
        raise ValueError(f"Config key 'eval_mode' must be one of {EVAL_MODES}")
    return mode


def bind_run_output_dir(
    config: EvalConfig,
    *,
    timestamp: str | None = None,
) -> EvalConfig:
    """Create ``output_dir/eval-<timestamp>/`` and point output paths inside it."""
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"eval-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    output_files = {name: run_dir / filename for name, filename in OUTPUT_FILES.items()}
    return replace(
        config,
        output_dir=run_dir,
        run_log=run_dir / config.run_log.name,
        output_files=output_files,
    )


def load_eval_config(path: Path) -> EvalConfig:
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
    prompt_sa = _require_str(raw, "prompt_judge_short_answer")
    prompt_oe = _require_str(raw, "prompt_judge_open_ended")
    prompt_ans = _require_str(raw, "prompt_eval_answer")
    top_p = _require_float(raw, "top_p")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("Config key 'top_p' must be in (0.0, 1.0]")

    threshold = _require_float(raw, "judge_pass_threshold")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Config key 'judge_pass_threshold' must be in [0.0, 1.0]")

    return EvalConfig(
        eval_questions=_resolve_path(config_dir, _require_str(raw, "eval_questions")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        run_log=_require_basename(raw, "run_log"),
        prompt_judge_short_answer=prompt_sa,
        prompt_judge_short_answer_path=_resolve_prompt(prompt_sa),
        prompt_judge_open_ended=prompt_oe,
        prompt_judge_open_ended_path=_resolve_prompt(prompt_oe),
        prompt_eval_answer=prompt_ans,
        prompt_eval_answer_path=_resolve_prompt(prompt_ans),
        eval_mode=_parse_eval_mode(raw),
        judge_model=_require_str(raw, "judge_model"),
        answer_model=_require_str(raw, "answer_model"),
        judge_pass_threshold=threshold,
        temperature=_require_float(raw, "temperature"),
        top_p=top_p,
        max_tokens=_require_int(raw, "max_tokens", minimum=1),
        reasoning=_require_reasoning(raw, "reasoning"),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=_parse_random_seed(raw),
        output_files={},
    )
