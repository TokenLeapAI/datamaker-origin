"""Load and validate Common Corpus curation configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "ocr_correct": "ocr_correct.md",
    "segment": "segment.md",
    "toxicity": "toxicity.md",
}

COLLECTIONS = (
    "open_government",
    "open_culture",
    "open_science",
    "open_code",
    "open_web",
    "open_semantic",
)

REQUIRED_KEYS = (
    "seed_data",
    "output_dir",
    "curated_output",
    "rejects_output",
    "run_log",
    "prompt_ocr_correct",
    "prompt_segment",
    "prompt_toxicity",
    "digit_density_threshold",
    "ocr_quality_threshold",
    "toxicity_max_severity",
    "model",
    "ocr_temperature",
    "segment_temperature",
    "toxicity_temperature",
    "ocr_max_tokens",
    "segment_max_tokens",
    "toxicity_max_tokens",
    "reasoning",
    "workers",
    "random_seed",
)

ALLOWED_KEYS = REQUIRED_KEYS

REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")


@dataclass(frozen=True)
class CommonCorpusConfig:
    seed_data: Path
    output_dir: Path
    curated_output: Path
    rejects_output: Path
    run_log: Path
    prompt_ocr_correct: str
    prompt_ocr_correct_path: Path
    prompt_segment: str
    prompt_segment_path: Path
    prompt_toxicity: str
    prompt_toxicity_path: Path
    digit_density_threshold: float
    ocr_quality_threshold: float
    toxicity_max_severity: int
    model: str
    ocr_temperature: float
    segment_temperature: float
    toxicity_temperature: float
    ocr_max_tokens: int
    segment_max_tokens: int
    toxicity_max_tokens: int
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


def bind_run_output_dir(
    config: CommonCorpusConfig,
    *,
    timestamp: str | None = None,
) -> CommonCorpusConfig:
    """Create ``output_dir/run-<timestamp>/`` and point output paths inside it."""
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        curated_output=run_dir / config.curated_output.name,
        rejects_output=run_dir / config.rejects_output.name,
        run_log=run_dir / config.run_log.name,
    )


def load_config(path: Path) -> CommonCorpusConfig:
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

    digit_density = _require_float(raw, "digit_density_threshold")
    if not 0.0 <= digit_density <= 1.0:
        raise ValueError("Config key 'digit_density_threshold' must be in [0.0, 1.0]")

    ocr_threshold = _require_float(raw, "ocr_quality_threshold")
    if not 0.0 <= ocr_threshold <= 1.0:
        raise ValueError("Config key 'ocr_quality_threshold' must be in [0.0, 1.0]")

    toxicity_max = _require_int(raw, "toxicity_max_severity", minimum=0)
    if toxicity_max > 3:
        raise ValueError("Config key 'toxicity_max_severity' must be in [0, 3]")

    prompt_ocr = _require_str(raw, "prompt_ocr_correct")
    prompt_seg = _require_str(raw, "prompt_segment")
    prompt_tox = _require_str(raw, "prompt_toxicity")

    return CommonCorpusConfig(
        seed_data=_resolve_path(config_dir, _require_str(raw, "seed_data")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        curated_output=_require_basename(raw, "curated_output"),
        rejects_output=_require_basename(raw, "rejects_output"),
        run_log=_require_basename(raw, "run_log"),
        prompt_ocr_correct=prompt_ocr,
        prompt_ocr_correct_path=_resolve_prompt(prompt_ocr),
        prompt_segment=prompt_seg,
        prompt_segment_path=_resolve_prompt(prompt_seg),
        prompt_toxicity=prompt_tox,
        prompt_toxicity_path=_resolve_prompt(prompt_tox),
        digit_density_threshold=digit_density,
        ocr_quality_threshold=ocr_threshold,
        toxicity_max_severity=toxicity_max,
        model=_require_str(raw, "model"),
        ocr_temperature=_require_float(raw, "ocr_temperature"),
        segment_temperature=_require_float(raw, "segment_temperature"),
        toxicity_temperature=_require_float(raw, "toxicity_temperature"),
        ocr_max_tokens=_require_int(raw, "ocr_max_tokens", minimum=1),
        segment_max_tokens=_require_int(raw, "segment_max_tokens", minimum=1),
        toxicity_max_tokens=_require_int(raw, "toxicity_max_tokens", minimum=1),
        reasoning=_require_reasoning(raw, "reasoning"),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=_parse_random_seed(raw),
    )
