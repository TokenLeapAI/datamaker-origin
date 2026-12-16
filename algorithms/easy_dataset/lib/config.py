"""Load and validate Easy Dataset configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "ga_generation": "ga_generation.md",
    "generate_questions": "generate_questions.md",
    "generate_answer": "generate_answer.md",
    "generate_answer_persona": "generate_answer_persona.md",
    "synthesize_cot": "synthesize_cot.md",
    "optimize_cot": "optimize_cot.md",
}

SYNTHESIS_MODES = ("naive", "persona")
EXPORT_FORMATS = ("qa", "alpaca", "sharegpt")

REQUIRED_KEYS = (
    "documents",
    "output_dir",
    "run_log",
    "prompt_ga_generation",
    "prompt_generate_questions",
    "prompt_generate_answer",
    "prompt_generate_answer_persona",
    "prompt_synthesize_cot",
    "prompt_optimize_cot",
    "synthesis_mode",
    "export_formats",
    "chunk_min_length",
    "chunk_max_length",
    "chunk_delimiters",
    "max_chunks",
    "ga_pairs_per_doc",
    "questions_per_chunk",
    "question_mark_dropout_prob",
    "cot_synthesis",
    "cot_optimize",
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

OUTPUT_FILES = {
    "chunks": "chunks.jsonl",
    "ga_pairs": "ga_pairs.jsonl",
    "qa": "qa.jsonl",
    "alpaca": "alpaca.jsonl",
    "sharegpt": "sharegpt.jsonl",
}


@dataclass(frozen=True)
class EasyDatasetConfig:
    documents: Path
    output_dir: Path
    run_log: Path
    prompt_ga_generation: str
    prompt_ga_generation_path: Path
    prompt_generate_questions: str
    prompt_generate_questions_path: Path
    prompt_generate_answer: str
    prompt_generate_answer_path: Path
    prompt_generate_answer_persona: str
    prompt_generate_answer_persona_path: Path
    prompt_synthesize_cot: str
    prompt_synthesize_cot_path: Path
    prompt_optimize_cot: str
    prompt_optimize_cot_path: Path
    synthesis_mode: str
    export_formats: tuple[str, ...]
    chunk_min_length: int
    chunk_max_length: int
    chunk_delimiters: tuple[str, ...]
    max_chunks: int
    ga_pairs_per_doc: int
    questions_per_chunk: int
    question_mark_dropout_prob: float
    cot_synthesis: bool
    cot_optimize: bool
    model: str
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


def _require_bool(data: dict[str, Any], key: str) -> bool:
    value = data[key]
    if not isinstance(value, bool):
        raise ValueError(f"Config key '{key}' must be a boolean")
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


def _parse_synthesis_mode(raw: dict[str, Any]) -> str:
    mode = _require_str(raw, "synthesis_mode").lower()
    if mode not in SYNTHESIS_MODES:
        raise ValueError(
            f"Config key 'synthesis_mode' must be one of {SYNTHESIS_MODES}"
        )
    return mode


def _parse_export_formats(raw: dict[str, Any]) -> tuple[str, ...]:
    value = raw["export_formats"]
    if not isinstance(value, list) or not value:
        raise ValueError("Config key 'export_formats' must be a non-empty list")
    formats: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("Each export_formats entry must be a non-empty string")
        fmt = item.strip().lower()
        if fmt not in EXPORT_FORMATS:
            raise ValueError(
                f"Unknown export format '{fmt}'. Allowed: {sorted(EXPORT_FORMATS)}"
            )
        if fmt in seen:
            continue
        seen.add(fmt)
        formats.append(fmt)
    return tuple(formats)


def _parse_delimiters(raw: dict[str, Any]) -> tuple[str, ...]:
    value = raw["chunk_delimiters"]
    if not isinstance(value, list) or not value:
        raise ValueError("Config key 'chunk_delimiters' must be a non-empty list")
    delimiters: list[str] = []
    for item in value:
        if not isinstance(item, str) or item == "":
            raise ValueError("Each chunk_delimiters entry must be a non-empty string")
        delimiters.append(item)
    return tuple(delimiters)


def bind_run_output_dir(
    config: EasyDatasetConfig,
    *,
    timestamp: str | None = None,
) -> EasyDatasetConfig:
    """Create ``output_dir/run-<timestamp>/`` and point output paths inside it."""
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    output_files = {name: run_dir / filename for name, filename in OUTPUT_FILES.items()}
    return replace(
        config,
        output_dir=run_dir,
        run_log=run_dir / config.run_log.name,
        output_files=output_files,
    )


def load_config(path: Path) -> EasyDatasetConfig:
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
    prompt_ga = _require_str(raw, "prompt_ga_generation")
    prompt_q = _require_str(raw, "prompt_generate_questions")
    prompt_a = _require_str(raw, "prompt_generate_answer")
    prompt_ap = _require_str(raw, "prompt_generate_answer_persona")
    prompt_cot = _require_str(raw, "prompt_synthesize_cot")
    prompt_opt = _require_str(raw, "prompt_optimize_cot")
    top_p = _require_float(raw, "top_p")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("Config key 'top_p' must be in (0.0, 1.0]")

    chunk_min = _require_int(raw, "chunk_min_length", minimum=1)
    chunk_max = _require_int(raw, "chunk_max_length", minimum=1)
    if chunk_min > chunk_max:
        raise ValueError("Config key 'chunk_min_length' must be <= 'chunk_max_length'")

    dropout = _require_float(raw, "question_mark_dropout_prob")
    if not 0.0 <= dropout <= 1.0:
        raise ValueError("Config key 'question_mark_dropout_prob' must be in [0.0, 1.0]")

    cot_synthesis = _require_bool(raw, "cot_synthesis")
    cot_optimize = _require_bool(raw, "cot_optimize")

    return EasyDatasetConfig(
        documents=_resolve_path(config_dir, _require_str(raw, "documents")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        run_log=_require_basename(raw, "run_log"),
        prompt_ga_generation=prompt_ga,
        prompt_ga_generation_path=_resolve_prompt(prompt_ga),
        prompt_generate_questions=prompt_q,
        prompt_generate_questions_path=_resolve_prompt(prompt_q),
        prompt_generate_answer=prompt_a,
        prompt_generate_answer_path=_resolve_prompt(prompt_a),
        prompt_generate_answer_persona=prompt_ap,
        prompt_generate_answer_persona_path=_resolve_prompt(prompt_ap),
        prompt_synthesize_cot=prompt_cot,
        prompt_synthesize_cot_path=_resolve_prompt(prompt_cot),
        prompt_optimize_cot=prompt_opt,
        prompt_optimize_cot_path=_resolve_prompt(prompt_opt),
        synthesis_mode=_parse_synthesis_mode(raw),
        export_formats=_parse_export_formats(raw),
        chunk_min_length=chunk_min,
        chunk_max_length=chunk_max,
        chunk_delimiters=_parse_delimiters(raw),
        max_chunks=_require_int(raw, "max_chunks", minimum=1),
        ga_pairs_per_doc=_require_int(raw, "ga_pairs_per_doc", minimum=1),
        questions_per_chunk=_require_int(raw, "questions_per_chunk", minimum=1),
        question_mark_dropout_prob=dropout,
        cot_synthesis=cot_synthesis,
        cot_optimize=cot_optimize,
        model=_require_str(raw, "model"),
        temperature=_require_float(raw, "temperature"),
        top_p=top_p,
        max_tokens=_require_int(raw, "max_tokens", minimum=1),
        reasoning=_require_reasoning(raw, "reasoning"),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=_parse_random_seed(raw),
        output_files={},
    )
