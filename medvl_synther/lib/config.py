"""Load and validate MedVLSynther configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "generate_mcq": "generate_mcq.md",
    "verify_mcq": "verify_mcq.md",
}

REQUIRED_KEYS = (
    "figures",
    "eval_stems",
    "output_dir",
    "vqa_output",
    "completion_output",
    "run_log",
    "prompt_generate_mcq",
    "prompt_verify_mcq",
    "max_samples",
    "min_score",
    "require_pass",
    "decontam_overlap",
    "ignore_image",
    "model",
    "generate_temperature",
    "verify_temperature",
    "generate_max_tokens",
    "verify_max_tokens",
    "reasoning",
    "workers",
    "random_seed",
)

ALLOWED_KEYS = REQUIRED_KEYS

REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


@dataclass(frozen=True)
class MedVLConfig:
    figures: Path
    eval_stems: Path
    output_dir: Path
    vqa_output: Path
    completion_output: Path
    run_log: Path
    prompt_generate_mcq: str
    prompt_generate_mcq_path: Path
    prompt_verify_mcq: str
    prompt_verify_mcq_path: Path
    max_samples: int
    min_score: float
    require_pass: bool
    decontam_overlap: float
    ignore_image: bool
    model: str
    generate_temperature: float
    verify_temperature: float
    generate_max_tokens: int
    verify_max_tokens: int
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


def _require_bool(data: dict[str, Any], key: str) -> bool:
    value = data[key]
    if not isinstance(value, bool):
        raise ValueError(f"Config key '{key}' must be a bool")
    return value


def _resolve_path(raw: str, *, base_dir: Path) -> Path:
    path = Path(raw)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def _resolve_prompt(name: str) -> tuple[str, Path]:
    if name not in PROMPT_TEMPLATES:
        raise ValueError(
            f"Unknown prompt template '{name}'. Expected one of: {sorted(PROMPT_TEMPLATES)}"
        )
    path = _PROMPTS_DIR / PROMPT_TEMPLATES[name]
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return name, path


def _parse_reasoning(value: Any) -> bool | str | int | dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in REASONING_EFFORTS:
            return text
        raise ValueError(
            f"Config key 'reasoning' string must be one of {REASONING_EFFORTS}, got {value!r}"
        )
    if isinstance(value, dict):
        return value
    raise ValueError("Config key 'reasoning' must be bool | str | int | dict | null")


def load_config(path: Path) -> MedVLConfig:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping")

    missing = [key for key in REQUIRED_KEYS if key not in raw]
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")
    unknown = [key for key in raw if key not in ALLOWED_KEYS]
    if unknown:
        raise ValueError(f"Config has unknown keys: {unknown}")

    base_dir = path.parent.resolve()
    gen_name, gen_path = _resolve_prompt(_require_str(raw, "prompt_generate_mcq"))
    ver_name, ver_path = _resolve_prompt(_require_str(raw, "prompt_verify_mcq"))

    output_dir = _resolve_path(_require_str(raw, "output_dir"), base_dir=base_dir)
    vqa_name = _require_str(raw, "vqa_output")
    completion_name = _require_str(raw, "completion_output")
    run_log_name = _require_str(raw, "run_log")

    return MedVLConfig(
        figures=_resolve_path(_require_str(raw, "figures"), base_dir=base_dir),
        eval_stems=_resolve_path(_require_str(raw, "eval_stems"), base_dir=base_dir),
        output_dir=output_dir,
        vqa_output=output_dir / vqa_name,
        completion_output=output_dir / completion_name,
        run_log=output_dir / run_log_name,
        prompt_generate_mcq=gen_name,
        prompt_generate_mcq_path=gen_path,
        prompt_verify_mcq=ver_name,
        prompt_verify_mcq_path=ver_path,
        max_samples=_require_int(raw, "max_samples", minimum=1),
        min_score=_require_float(raw, "min_score"),
        require_pass=_require_bool(raw, "require_pass"),
        decontam_overlap=_require_float(raw, "decontam_overlap"),
        ignore_image=_require_bool(raw, "ignore_image"),
        model=_require_str(raw, "model"),
        generate_temperature=_require_float(raw, "generate_temperature"),
        verify_temperature=_require_float(raw, "verify_temperature"),
        generate_max_tokens=_require_int(raw, "generate_max_tokens", minimum=1),
        verify_max_tokens=_require_int(raw, "verify_max_tokens", minimum=1),
        reasoning=_parse_reasoning(raw["reasoning"]),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=raw["random_seed"]
        if raw["random_seed"] is None
        else _require_int(raw, "random_seed", minimum=0),
    )


def bind_run_output_dir(config: MedVLConfig, *, run_id: str | None = None) -> MedVLConfig:
    stamp = run_id or datetime.now().strftime("run-%Y%m%d-%H%M%S")
    run_dir = config.output_dir / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        vqa_output=run_dir / config.vqa_output.name,
        completion_output=run_dir / config.completion_output.name,
        run_log=run_dir / config.run_log.name,
    )
