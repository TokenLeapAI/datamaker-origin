"""Load and validate SynthesizRR configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "icl_example": "icl_example.md",
    "task_inversion": "task_inversion.md",
}

REQUIRED_KEYS = (
    "seed_data",
    "corpus",
    "output_dir",
    "retrieval_output",
    "retricl_output",
    "synth_output",
    "run_log",
    "prompt_icl_example",
    "prompt_task_inversion",
    "label_verbalizer",
    "expansion_factor",
    "retrieval_top_k",
    "sim_min",
    "sim_max",
    "num_shots",
    "max_doc_tokens",
    "rejection_phrase",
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


@dataclass(frozen=True)
class SynthesizRRConfig:
    seed_data: Path
    corpus: Path
    output_dir: Path
    retrieval_output: Path
    retricl_output: Path
    synth_output: Path
    run_log: Path
    prompt_icl_example: str
    prompt_icl_example_path: Path
    prompt_task_inversion: str
    prompt_task_inversion_path: Path
    label_verbalizer: dict[str, str]
    expansion_factor: int
    retrieval_top_k: int
    sim_min: float
    sim_max: float
    num_shots: int
    max_doc_tokens: int
    rejection_phrase: str
    model: str
    temperature: float
    top_p: float
    max_tokens: int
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


def _parse_label_verbalizer(raw: dict[str, Any]) -> dict[str, str]:
    value = raw["label_verbalizer"]
    if not isinstance(value, dict) or not value:
        raise ValueError("Config key 'label_verbalizer' must be a non-empty mapping")
    verbalizer: dict[str, str] = {}
    for key, val in value.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("label_verbalizer keys must be non-empty strings")
        if not isinstance(val, str) or not val.strip():
            raise ValueError(
                f"label_verbalizer['{key}'] must be a non-empty string"
            )
        verbalizer[key.strip()] = val.strip()
    return verbalizer


def bind_run_output_dir(
    config: SynthesizRRConfig,
    *,
    timestamp: str | None = None,
) -> SynthesizRRConfig:
    """Create ``output_dir/run-<timestamp>/`` and point output paths inside it."""
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        retrieval_output=run_dir / config.retrieval_output.name,
        retricl_output=run_dir / config.retricl_output.name,
        synth_output=run_dir / config.synth_output.name,
        run_log=run_dir / config.run_log.name,
    )


def load_config(path: Path) -> SynthesizRRConfig:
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
    sim_min = _require_float(raw, "sim_min")
    sim_max = _require_float(raw, "sim_max")
    if not (0.0 <= sim_min <= sim_max <= 1.0):
        raise ValueError(
            f"Require 0 <= sim_min <= sim_max <= 1; got ({sim_min}, {sim_max})"
        )

    prompt_icl = _require_str(raw, "prompt_icl_example")
    prompt_task = _require_str(raw, "prompt_task_inversion")

    return SynthesizRRConfig(
        seed_data=_resolve_path(config_dir, _require_str(raw, "seed_data")),
        corpus=_resolve_path(config_dir, _require_str(raw, "corpus")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        retrieval_output=_require_basename(raw, "retrieval_output"),
        retricl_output=_require_basename(raw, "retricl_output"),
        synth_output=_require_basename(raw, "synth_output"),
        run_log=_require_basename(raw, "run_log"),
        prompt_icl_example=prompt_icl,
        prompt_icl_example_path=_resolve_prompt(prompt_icl),
        prompt_task_inversion=prompt_task,
        prompt_task_inversion_path=_resolve_prompt(prompt_task),
        label_verbalizer=_parse_label_verbalizer(raw),
        expansion_factor=_require_int(raw, "expansion_factor", minimum=1),
        retrieval_top_k=_require_int(raw, "retrieval_top_k", minimum=1),
        sim_min=sim_min,
        sim_max=sim_max,
        num_shots=_require_int(raw, "num_shots", minimum=0),
        max_doc_tokens=_require_int(raw, "max_doc_tokens", minimum=1),
        rejection_phrase=_require_str(raw, "rejection_phrase"),
        model=_require_str(raw, "model"),
        temperature=_require_float(raw, "temperature"),
        top_p=_require_float(raw, "top_p"),
        max_tokens=_require_int(raw, "max_tokens", minimum=1),
        reasoning=_require_reasoning(raw, "reasoning"),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=_parse_random_seed(raw),
    )
