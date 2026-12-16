"""Load and validate DataArc SDG configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "keyword_extraction": "keyword_extraction.md",
    "pattern_generation": "pattern_generation.md",
    "sample_generation": "sample_generation.md",
    "harder_sample": "harder_sample.md",
    "simpler_sample": "simpler_sample.md",
    "llm_judge_comparison": "llm_judge_comparison.md",
}

REQUIRED_KEYS = (
    "documents",
    "demo_examples",
    "output_dir",
    "passages_output",
    "initial_output",
    "solved_output",
    "learnable_output",
    "unsolved_output",
    "run_log",
    "task_name",
    "domain",
    "task_instruction",
    "input_instruction",
    "output_instruction",
    "answer_tag",
    "answer_instruction",
    "num_samples",
    "chunk_size",
    "chunk_overlap",
    "max_chunks",
    "top_k",
    "passage_char_limit",
    "prompt_keyword_extraction",
    "prompt_pattern_generation",
    "prompt_sample_generation",
    "prompt_harder_sample",
    "prompt_simpler_sample",
    "prompt_llm_judge_comparison",
    "model",
    "base_model",
    "generation_temperature",
    "vote_temperature",
    "inference_temperature",
    "scoring_temperature",
    "harder_temperature",
    "easier_temperature",
    "max_tokens",
    "top_p",
    "reasoning",
    "vote_n",
    "scoring_n",
    "numeric_tolerance",
    "comparison_method",
    "enable_translation",
    "workers",
    "random_seed",
)

ALLOWED_KEYS = REQUIRED_KEYS

REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")
COMPARISON_METHODS = ("exact_match", "llm_judge")


@dataclass(frozen=True)
class DataArcConfig:
    documents: Path
    demo_examples: Path | None
    output_dir: Path
    passages_output: Path
    initial_output: Path
    solved_output: Path
    learnable_output: Path
    unsolved_output: Path
    run_log: Path
    task_name: str
    domain: str
    task_instruction: str
    input_instruction: str
    output_instruction: str
    answer_tag: str
    answer_instruction: str
    num_samples: int
    chunk_size: int
    chunk_overlap: int
    max_chunks: int
    top_k: int
    passage_char_limit: int
    prompt_keyword_extraction: str
    prompt_keyword_extraction_path: Path
    prompt_pattern_generation: str
    prompt_pattern_generation_path: Path
    prompt_sample_generation: str
    prompt_sample_generation_path: Path
    prompt_harder_sample: str
    prompt_harder_sample_path: Path
    prompt_simpler_sample: str
    prompt_simpler_sample_path: Path
    prompt_llm_judge_comparison: str
    prompt_llm_judge_comparison_path: Path
    model: str
    base_model: str
    generation_temperature: float
    vote_temperature: float
    inference_temperature: float
    scoring_temperature: float
    harder_temperature: float
    easier_temperature: float
    max_tokens: int
    top_p: float
    reasoning: bool | str | int | dict[str, Any] | None
    vote_n: int
    scoring_n: int
    numeric_tolerance: float | None
    comparison_method: str
    enable_translation: bool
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


def _require_bool(data: dict[str, Any], key: str) -> bool:
    value = data[key]
    if not isinstance(value, bool):
        raise ValueError(f"Config key '{key}' must be a bool")
    return value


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


def _parse_numeric_tolerance(raw: dict[str, Any]) -> float | None:
    value = raw["numeric_tolerance"]
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Config key 'numeric_tolerance' must be a number or null")
    return float(value)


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


def _optional_demo_path(config_dir: Path, raw: dict[str, Any]) -> Path | None:
    value = raw["demo_examples"]
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("Config key 'demo_examples' must be a string path or null")
    stripped = value.strip()
    if not stripped or stripped.lower() in {"null", "none", ""}:
        return None
    return _resolve_path(config_dir, stripped)


def bind_run_output_dir(
    config: DataArcConfig,
    *,
    timestamp: str | None = None,
) -> DataArcConfig:
    """Create ``output_dir/run-<timestamp>/`` and point output paths inside it."""
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        passages_output=run_dir / config.passages_output.name,
        initial_output=run_dir / config.initial_output.name,
        solved_output=run_dir / config.solved_output.name,
        learnable_output=run_dir / config.learnable_output.name,
        unsolved_output=run_dir / config.unsolved_output.name,
        run_log=run_dir / config.run_log.name,
    )


def load_config(path: Path) -> DataArcConfig:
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
    comparison = _require_str(raw, "comparison_method")
    if comparison not in COMPARISON_METHODS:
        raise ValueError(
            f"Config key 'comparison_method' must be one of {COMPARISON_METHODS}"
        )

    prompts = {
        key: _require_str(raw, key)
        for key in (
            "prompt_keyword_extraction",
            "prompt_pattern_generation",
            "prompt_sample_generation",
            "prompt_harder_sample",
            "prompt_simpler_sample",
            "prompt_llm_judge_comparison",
        )
    }

    return DataArcConfig(
        documents=_resolve_path(config_dir, _require_str(raw, "documents")),
        demo_examples=_optional_demo_path(config_dir, raw),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        passages_output=_require_basename(raw, "passages_output"),
        initial_output=_require_basename(raw, "initial_output"),
        solved_output=_require_basename(raw, "solved_output"),
        learnable_output=_require_basename(raw, "learnable_output"),
        unsolved_output=_require_basename(raw, "unsolved_output"),
        run_log=_require_basename(raw, "run_log"),
        task_name=_require_str(raw, "task_name"),
        domain=_require_str(raw, "domain"),
        task_instruction=_require_str(raw, "task_instruction"),
        input_instruction=_require_str(raw, "input_instruction"),
        output_instruction=_require_str(raw, "output_instruction"),
        answer_tag=_require_str(raw, "answer_tag"),
        answer_instruction=_require_str(raw, "answer_instruction"),
        num_samples=_require_int(raw, "num_samples", minimum=1),
        chunk_size=_require_int(raw, "chunk_size", minimum=1),
        chunk_overlap=_require_int(raw, "chunk_overlap", minimum=0),
        max_chunks=_require_int(raw, "max_chunks", minimum=1),
        top_k=_require_int(raw, "top_k", minimum=1),
        passage_char_limit=_require_int(raw, "passage_char_limit", minimum=1),
        prompt_keyword_extraction=prompts["prompt_keyword_extraction"],
        prompt_keyword_extraction_path=_resolve_prompt(prompts["prompt_keyword_extraction"]),
        prompt_pattern_generation=prompts["prompt_pattern_generation"],
        prompt_pattern_generation_path=_resolve_prompt(prompts["prompt_pattern_generation"]),
        prompt_sample_generation=prompts["prompt_sample_generation"],
        prompt_sample_generation_path=_resolve_prompt(prompts["prompt_sample_generation"]),
        prompt_harder_sample=prompts["prompt_harder_sample"],
        prompt_harder_sample_path=_resolve_prompt(prompts["prompt_harder_sample"]),
        prompt_simpler_sample=prompts["prompt_simpler_sample"],
        prompt_simpler_sample_path=_resolve_prompt(prompts["prompt_simpler_sample"]),
        prompt_llm_judge_comparison=prompts["prompt_llm_judge_comparison"],
        prompt_llm_judge_comparison_path=_resolve_prompt(prompts["prompt_llm_judge_comparison"]),
        model=_require_str(raw, "model"),
        base_model=_require_str(raw, "base_model"),
        generation_temperature=_require_float(raw, "generation_temperature"),
        vote_temperature=_require_float(raw, "vote_temperature"),
        inference_temperature=_require_float(raw, "inference_temperature"),
        scoring_temperature=_require_float(raw, "scoring_temperature"),
        harder_temperature=_require_float(raw, "harder_temperature"),
        easier_temperature=_require_float(raw, "easier_temperature"),
        max_tokens=_require_int(raw, "max_tokens", minimum=1),
        top_p=_require_float(raw, "top_p"),
        reasoning=_require_reasoning(raw, "reasoning"),
        vote_n=_require_int(raw, "vote_n", minimum=1),
        scoring_n=_require_int(raw, "scoring_n", minimum=1),
        numeric_tolerance=_parse_numeric_tolerance(raw),
        comparison_method=comparison,
        enable_translation=_require_bool(raw, "enable_translation"),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=_parse_random_seed(raw),
    )
