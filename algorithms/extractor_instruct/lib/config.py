"""Load and validate ExTrActor quick-run configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "explorer_single": "explorer_single.md",
    "explorer_retrieval": "explorer_retrieval.md",
    "tracker_single": "tracker_single.md",
    "actor_react": "actor_react.md",
}

REQUIRED_KEYS = (
    "papers",
    "evaluations",
    "output_dir",
    "examples_output",
    "sharegpt_output",
    "run_log",
    "prompt_explorer_single",
    "prompt_explorer_retrieval",
    "prompt_tracker_single",
    "prompt_actor_react",
    "modes",
    "n_examples",
    "explore_func",
    "explore_attempts",
    "max_turns",
    "window_size",
    "retrieve_limit",
    "model",
    "temperature",
    "max_tokens",
    "reasoning",
    "workers",
    "random_seed",
)

ALLOWED_KEYS = REQUIRED_KEYS

REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")
ALLOWED_MODES = ("single", "retrieval", "comprehensive", "multiple")
ALLOWED_EXPLORE_FUNCS = (
    "single_text",
    "single_table",
    "single_formula",
    "random",
)


@dataclass(frozen=True)
class ExtractorConfig:
    papers: Path
    evaluations: Path
    output_dir: Path
    examples_output: Path
    sharegpt_output: Path
    run_log: Path
    prompt_explorer_single: str
    prompt_explorer_single_path: Path
    prompt_explorer_retrieval: str
    prompt_explorer_retrieval_path: Path
    prompt_tracker_single: str
    prompt_tracker_single_path: Path
    prompt_actor_react: str
    prompt_actor_react_path: Path
    modes: tuple[str, ...]
    n_examples: int
    explore_func: str
    explore_attempts: int
    max_turns: int
    window_size: int
    retrieve_limit: int
    model: str
    temperature: float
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


def _parse_modes(raw: dict[str, Any]) -> tuple[str, ...]:
    value = raw["modes"]
    if not isinstance(value, list) or not value:
        raise ValueError("Config key 'modes' must be a non-empty list")
    modes: list[str] = []
    for item in value:
        if not isinstance(item, str) or item.strip() not in ALLOWED_MODES:
            raise ValueError(
                f"Config key 'modes' entries must be one of {ALLOWED_MODES}"
            )
        modes.append(item.strip())
    return tuple(modes)


def bind_run_output_dir(
    config: ExtractorConfig,
    *,
    timestamp: str | None = None,
) -> ExtractorConfig:
    """Create ``output_dir/run-<timestamp>/`` and point output paths inside it."""
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        examples_output=run_dir / config.examples_output.name,
        sharegpt_output=run_dir / config.sharegpt_output.name,
        run_log=run_dir / config.run_log.name,
    )


def load_config(path: Path) -> ExtractorConfig:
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
    explore_func = _require_str(raw, "explore_func")
    if explore_func not in ALLOWED_EXPLORE_FUNCS:
        raise ValueError(
            f"Config key 'explore_func' must be one of {ALLOWED_EXPLORE_FUNCS}"
        )

    prompt_explorer_single = _require_str(raw, "prompt_explorer_single")
    prompt_explorer_retrieval = _require_str(raw, "prompt_explorer_retrieval")
    prompt_tracker = _require_str(raw, "prompt_tracker_single")
    prompt_actor = _require_str(raw, "prompt_actor_react")

    return ExtractorConfig(
        papers=_resolve_path(config_dir, _require_str(raw, "papers")),
        evaluations=_resolve_path(config_dir, _require_str(raw, "evaluations")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        examples_output=_require_basename(raw, "examples_output"),
        sharegpt_output=_require_basename(raw, "sharegpt_output"),
        run_log=_require_basename(raw, "run_log"),
        prompt_explorer_single=prompt_explorer_single,
        prompt_explorer_single_path=_resolve_prompt(prompt_explorer_single),
        prompt_explorer_retrieval=prompt_explorer_retrieval,
        prompt_explorer_retrieval_path=_resolve_prompt(prompt_explorer_retrieval),
        prompt_tracker_single=prompt_tracker,
        prompt_tracker_single_path=_resolve_prompt(prompt_tracker),
        prompt_actor_react=prompt_actor,
        prompt_actor_react_path=_resolve_prompt(prompt_actor),
        modes=_parse_modes(raw),
        n_examples=_require_int(raw, "n_examples", minimum=1),
        explore_func=explore_func,
        explore_attempts=_require_int(raw, "explore_attempts", minimum=1),
        max_turns=_require_int(raw, "max_turns", minimum=1),
        window_size=_require_int(raw, "window_size", minimum=1),
        retrieve_limit=_require_int(raw, "retrieve_limit", minimum=1),
        model=_require_str(raw, "model"),
        temperature=_require_float(raw, "temperature"),
        max_tokens=_require_int(raw, "max_tokens", minimum=1),
        reasoning=_require_reasoning(raw, "reasoning"),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=_parse_random_seed(raw),
    )
