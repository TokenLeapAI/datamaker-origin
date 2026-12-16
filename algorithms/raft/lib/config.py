"""Load and validate RAFT configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "generate_questions": "generate_questions.md",
    "generate_cot_answer": "generate_cot_answer.md",
    "generate_api_questions": "generate_api_questions.md",
    "generate_api_answer": "generate_api_answer.md",
}

DOCTYPE_VALUES = ("general", "api")
CHUNKER_VALUES = ("whitespace", "semantic")
TRIPLET_TYPE_BY_DOCTYPE = {
    "general": "general",
    "api": "api call",
}

REQUIRED_KEYS = (
    "doctype",
    "documents",
    "output_dir",
    "triplets_output",
    "completion_output",
    "run_log",
    "prompt_generate_questions",
    "prompt_generate_cot_answer",
    "chunker",
    "chunk_size",
    "embedding_model",
    "questions_per_chunk",
    "distractors",
    "oracle_probability",
    "model",
    "question_temperature",
    "cot_temperature",
    "question_max_tokens",
    "cot_max_tokens",
    "reasoning",
    "workers",
    "random_seed",
)

ALLOWED_KEYS = REQUIRED_KEYS

REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


@dataclass(frozen=True)
class RaftConfig:
    doctype: str
    documents: Path
    output_dir: Path
    triplets_output: Path
    completion_output: Path
    run_log: Path
    prompt_generate_questions: str
    prompt_generate_questions_path: Path
    prompt_generate_cot_answer: str
    prompt_generate_cot_answer_path: Path
    chunker: str
    chunk_size: int
    embedding_model: str
    questions_per_chunk: int
    distractors: int
    oracle_probability: float
    model: str
    question_temperature: float
    cot_temperature: float
    question_max_tokens: int
    cot_max_tokens: int
    reasoning: bool | str | int | dict[str, Any] | None
    workers: int
    random_seed: int | None

    @property
    def triplet_type(self) -> str:
        return TRIPLET_TYPE_BY_DOCTYPE[self.doctype]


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
    config: RaftConfig,
    *,
    timestamp: str | None = None,
) -> RaftConfig:
    """Create ``output_dir/run-<timestamp>/`` and point output paths inside it."""
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        triplets_output=run_dir / config.triplets_output.name,
        completion_output=run_dir / config.completion_output.name,
        run_log=run_dir / config.run_log.name,
    )


def load_config(path: Path) -> RaftConfig:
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
    oracle_p = _require_float(raw, "oracle_probability")
    if not 0.0 <= oracle_p <= 1.0:
        raise ValueError("Config key 'oracle_probability' must be in [0.0, 1.0]")

    doctype = _require_str(raw, "doctype").lower()
    if doctype not in DOCTYPE_VALUES:
        raise ValueError(
            f"Config key 'doctype' must be one of {DOCTYPE_VALUES}, got '{doctype}'"
        )

    prompt_q = _require_str(raw, "prompt_generate_questions")
    prompt_cot = _require_str(raw, "prompt_generate_cot_answer")
    if doctype == "api":
        if prompt_q != "generate_api_questions":
            raise ValueError(
                "Config doctype 'api' requires prompt_generate_questions: generate_api_questions"
            )
        if prompt_cot != "generate_api_answer":
            raise ValueError(
                "Config doctype 'api' requires prompt_generate_cot_answer: generate_api_answer"
            )
    elif prompt_q == "generate_api_questions" or prompt_cot == "generate_api_answer":
        raise ValueError(
            "API prompts require doctype: api "
            "(prompt_generate_questions / prompt_generate_cot_answer)"
        )

    chunker = _require_str(raw, "chunker").lower()
    if chunker not in CHUNKER_VALUES:
        raise ValueError(
            f"Config key 'chunker' must be one of {CHUNKER_VALUES}, got '{chunker}'"
        )

    return RaftConfig(
        doctype=doctype,
        documents=_resolve_path(config_dir, _require_str(raw, "documents")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        triplets_output=_require_basename(raw, "triplets_output"),
        completion_output=_require_basename(raw, "completion_output"),
        run_log=_require_basename(raw, "run_log"),
        prompt_generate_questions=prompt_q,
        prompt_generate_questions_path=_resolve_prompt(prompt_q),
        prompt_generate_cot_answer=prompt_cot,
        prompt_generate_cot_answer_path=_resolve_prompt(prompt_cot),
        chunker=chunker,
        chunk_size=_require_int(raw, "chunk_size", minimum=1),
        embedding_model=_require_str(raw, "embedding_model"),
        questions_per_chunk=_require_int(raw, "questions_per_chunk", minimum=1),
        distractors=_require_int(raw, "distractors", minimum=0),
        oracle_probability=oracle_p,
        model=_require_str(raw, "model"),
        question_temperature=_require_float(raw, "question_temperature"),
        cot_temperature=_require_float(raw, "cot_temperature"),
        question_max_tokens=_require_int(raw, "question_max_tokens", minimum=1),
        cot_max_tokens=_require_int(raw, "cot_max_tokens", minimum=1),
        reasoning=_require_reasoning(raw, "reasoning"),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=_parse_random_seed(raw),
    )
