"""Load and validate DESIGNER configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES = {
    "extract_logic": "extract_logic.md",
    "select_and_synthesize": "select_and_synthesize.md",
    "synthesize_response": "synthesize_response.md",
}

REQUIRED_KEYS = (
    "questions",
    "documents",
    "benchmarks",
    "output_dir",
    "corpus_output",
    "logics_output",
    "rejected_output",
    "run_log",
    "prompt_extract_logic",
    "prompt_select_and_synthesize",
    "prompt_synthesize_response",
    "logic_dedup_threshold",
    "retrieve_k",
    "minhash_threshold",
    "decontam_ngram",
    "model",
    "extract_temperature",
    "synth_temperature",
    "response_temperature",
    "extract_max_tokens",
    "synth_max_tokens",
    "response_max_tokens",
    "reasoning",
    "workers",
)

ALLOWED_KEYS = REQUIRED_KEYS
REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


@dataclass(frozen=True)
class DesignerConfig:
    questions: Path
    documents: Path
    benchmarks: Path
    output_dir: Path
    corpus_output: Path
    logics_output: Path
    rejected_output: Path
    run_log: Path
    prompt_extract_logic: str
    prompt_extract_logic_path: Path
    prompt_select_and_synthesize: str
    prompt_select_and_synthesize_path: Path
    prompt_synthesize_response: str
    prompt_synthesize_response_path: Path
    logic_dedup_threshold: float
    retrieve_k: int
    minhash_threshold: float
    decontam_ngram: int
    model: str
    extract_temperature: float
    synth_temperature: float
    response_temperature: float
    extract_max_tokens: int
    synth_max_tokens: int
    response_max_tokens: int
    reasoning: bool | str | int | dict[str, Any] | None
    workers: int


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
        raise ValueError(f"Config key '{key}' string must be one of {REASONING_EFFORTS}")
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
    if not name or name in {".", ".."} or name != value:
        raise ValueError(f"Config key '{key}' must be a file name, not a path")
    return Path(name)


def _resolve_prompt(name: str) -> Path:
    if name not in PROMPT_TEMPLATES:
        raise ValueError(f"Unknown prompt name '{name}'")
    path = _PROMPTS_DIR / PROMPT_TEMPLATES[name]
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path


def bind_run_output_dir(
    config: DesignerConfig,
    *,
    timestamp: str | None = None,
) -> DesignerConfig:
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        corpus_output=run_dir / config.corpus_output.name,
        logics_output=run_dir / config.logics_output.name,
        rejected_output=run_dir / config.rejected_output.name,
        run_log=run_dir / config.run_log.name,
    )


def load_config(path: Path) -> DesignerConfig:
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
    for key, expected in (
        ("prompt_extract_logic", "extract_logic"),
        ("prompt_select_and_synthesize", "select_and_synthesize"),
        ("prompt_synthesize_response", "synthesize_response"),
    ):
        if _require_str(raw, key) != expected:
            raise ValueError(f"Config key '{key}' must be '{expected}'")

    dedup = _require_float(raw, "logic_dedup_threshold")
    if not 0.0 < dedup <= 1.0:
        raise ValueError("logic_dedup_threshold must be in (0,1]")
    minh = _require_float(raw, "minhash_threshold")
    if not 0.0 < minh <= 1.0:
        raise ValueError("minhash_threshold must be in (0,1]")

    return DesignerConfig(
        questions=_resolve_path(config_dir, _require_str(raw, "questions")),
        documents=_resolve_path(config_dir, _require_str(raw, "documents")),
        benchmarks=_resolve_path(config_dir, _require_str(raw, "benchmarks")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        corpus_output=_require_basename(raw, "corpus_output"),
        logics_output=_require_basename(raw, "logics_output"),
        rejected_output=_require_basename(raw, "rejected_output"),
        run_log=_require_basename(raw, "run_log"),
        prompt_extract_logic="extract_logic",
        prompt_extract_logic_path=_resolve_prompt("extract_logic"),
        prompt_select_and_synthesize="select_and_synthesize",
        prompt_select_and_synthesize_path=_resolve_prompt("select_and_synthesize"),
        prompt_synthesize_response="synthesize_response",
        prompt_synthesize_response_path=_resolve_prompt("synthesize_response"),
        logic_dedup_threshold=dedup,
        retrieve_k=_require_int(raw, "retrieve_k", minimum=1),
        minhash_threshold=minh,
        decontam_ngram=_require_int(raw, "decontam_ngram", minimum=1),
        model=_require_str(raw, "model"),
        extract_temperature=_require_float(raw, "extract_temperature"),
        synth_temperature=_require_float(raw, "synth_temperature"),
        response_temperature=_require_float(raw, "response_temperature"),
        extract_max_tokens=_require_int(raw, "extract_max_tokens", minimum=1),
        synth_max_tokens=_require_int(raw, "synth_max_tokens", minimum=1),
        response_max_tokens=_require_int(raw, "response_max_tokens", minimum=1),
        reasoning=_require_reasoning(raw, "reasoning"),
        workers=_require_int(raw, "workers", minimum=1),
    )
