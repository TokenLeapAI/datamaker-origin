"""Load and validate Ski configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from lib.format_modes import ALL_MODES

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "generate_questions": "generate_questions.md",
    "generate_qa": "generate_qa.md",
}

REQUIRED_KEYS = (
    "documents",
    "output_dir",
    "run_log",
    "prompt_generate_questions",
    "prompt_generate_qa",
    "ski_modes",
    "ngrams",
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

MODE_OUTPUT_FILES = {
    "q": "ski_q.jsonl",
    "qc": "ski_qc.jsonl",
    "qc-asm": "ski_qc_asm.jsonl",
    "qa": "ski_qa.jsonl",
    "qa-asm": "ski_qa_asm.jsonl",
    "qca": "ski_qca.jsonl",
    "qca-asm": "ski_qca_asm.jsonl",
}


@dataclass(frozen=True)
class SkiConfig:
    documents: Path
    output_dir: Path
    run_log: Path
    prompt_generate_questions: str
    prompt_generate_questions_path: Path
    prompt_generate_qa: str
    prompt_generate_qa_path: Path
    ski_modes: tuple[str, ...]
    ngrams: tuple[int, ...]
    model: str
    temperature: float
    top_p: float
    max_tokens: int
    reasoning: bool | str | int | dict[str, Any] | None
    workers: int
    random_seed: int | None
    mode_outputs: dict[str, Path]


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


def _parse_modes(raw: dict[str, Any]) -> tuple[str, ...]:
    value = raw["ski_modes"]
    if not isinstance(value, list) or not value:
        raise ValueError("Config key 'ski_modes' must be a non-empty list")
    modes: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("Each ski_modes entry must be a non-empty string")
        mode = item.strip().lower()
        if mode not in ALL_MODES:
            raise ValueError(
                f"Unknown ski mode '{mode}'. Allowed: {sorted(ALL_MODES)}"
            )
        if mode in seen:
            continue
        seen.add(mode)
        modes.append(mode)
    return tuple(modes)


def _parse_ngrams(raw: dict[str, Any]) -> tuple[int, ...]:
    value = raw["ngrams"]
    if not isinstance(value, list) or not value:
        raise ValueError("Config key 'ngrams' must be a non-empty list")
    ngrams: list[int] = []
    seen: set[int] = set()
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item < 1:
            raise ValueError("Each ngrams entry must be an int >= 1")
        if item in seen:
            continue
        seen.add(item)
        ngrams.append(item)
    return tuple(sorted(ngrams))


def bind_run_output_dir(
    config: SkiConfig,
    *,
    timestamp: str | None = None,
) -> SkiConfig:
    """Create ``output_dir/run-<timestamp>/`` and point output paths inside it."""
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    mode_outputs = {
        mode: run_dir / MODE_OUTPUT_FILES[mode] for mode in config.ski_modes
    }
    return replace(
        config,
        output_dir=run_dir,
        run_log=run_dir / config.run_log.name,
        mode_outputs=mode_outputs,
    )


def load_config(path: Path) -> SkiConfig:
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
    modes = _parse_modes(raw)
    ngrams = _parse_ngrams(raw)
    prompt_q = _require_str(raw, "prompt_generate_questions")
    prompt_qa = _require_str(raw, "prompt_generate_qa")
    top_p = _require_float(raw, "top_p")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("Config key 'top_p' must be in (0.0, 1.0]")

    return SkiConfig(
        documents=_resolve_path(config_dir, _require_str(raw, "documents")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        run_log=_require_basename(raw, "run_log"),
        prompt_generate_questions=prompt_q,
        prompt_generate_questions_path=_resolve_prompt(prompt_q),
        prompt_generate_qa=prompt_qa,
        prompt_generate_qa_path=_resolve_prompt(prompt_qa),
        ski_modes=modes,
        ngrams=ngrams,
        model=_require_str(raw, "model"),
        temperature=_require_float(raw, "temperature"),
        top_p=top_p,
        max_tokens=_require_int(raw, "max_tokens", minimum=1),
        reasoning=_require_reasoning(raw, "reasoning"),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=_parse_random_seed(raw),
        mode_outputs={},
    )
