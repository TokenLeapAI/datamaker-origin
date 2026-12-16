"""Load and validate Graph-S3 instruct configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "interactive_retriever": "interactive_retriever.md",
}

REQUIRED_KEYS = (
    "graph_data",
    "seed_data",
    "output_dir",
    "run_log",
    "prompt_interactive_retriever",
    "t_max",
    "llm_rollouts_per_seed",
    "random_rollouts_per_seed",
    "reward_c1",
    "reward_c2",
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
class GraphS3Config:
    graph_data: Path
    seed_data: Path
    output_dir: Path
    run_log: Path
    prompt_interactive_retriever: str
    prompt_interactive_retriever_path: Path
    t_max: int
    llm_rollouts_per_seed: int
    random_rollouts_per_seed: int
    reward_c1: float
    reward_c2: float
    model: str
    temperature: float
    top_p: float
    max_tokens: int
    reasoning: bool | str | int | dict[str, Any] | None
    workers: int
    random_seed: int | None
    sft_output: Path
    rl_output: Path
    trajectories_output: Path


def _require_str(raw: dict[str, Any], key: str) -> str:
    value = raw[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Config key '{key}' must be a non-empty string")
    return value.strip()


def _require_int(raw: dict[str, Any], key: str, *, minimum: int | None = None) -> int:
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Config key '{key}' must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"Config key '{key}' must be >= {minimum}")
    return value


def _require_float(raw: dict[str, Any], key: str) -> float:
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Config key '{key}' must be a number")
    return float(value)


def _parse_reasoning(raw: dict[str, Any]) -> bool | str | int | dict[str, Any] | None:
    value = raw["reasoning"]
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in REASONING_EFFORTS:
            return cleaned
        raise ValueError(
            "Config key 'reasoning' string must be one of: "
            + ", ".join(REASONING_EFFORTS)
        )
    if isinstance(value, int) and not isinstance(value, bool):
        if value < 0:
            raise ValueError("Config key 'reasoning' int must be non-negative")
        return value
    if isinstance(value, dict):
        return value
    raise ValueError("Config key 'reasoning' has unsupported type")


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
    config: GraphS3Config,
    *,
    timestamp: str | None = None,
) -> GraphS3Config:
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        run_log=run_dir / config.run_log.name,
        sft_output=run_dir / "sft_steps.jsonl",
        rl_output=run_dir / "rl_steps.jsonl",
        trajectories_output=run_dir / "trajectories.jsonl",
    )


def load_config(config_path: Path) -> GraphS3Config:
    config_path = config_path.resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a YAML mapping: {config_path}")

    missing = [key for key in REQUIRED_KEYS if key not in raw]
    if missing:
        raise ValueError(f"Missing required config key(s): {', '.join(missing)}")
    extra = [key for key in raw if key not in ALLOWED_KEYS]
    if extra:
        raise ValueError(f"Unknown config key(s): {', '.join(extra)}")

    config_dir = config_path.parent
    prompt_name = _require_str(raw, "prompt_interactive_retriever")
    top_p = _require_float(raw, "top_p")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("Config key 'top_p' must be in (0.0, 1.0]")

    output_dir = _resolve_path(config_dir, _require_str(raw, "output_dir"))
    run_log_name = _require_basename(raw, "run_log")

    return GraphS3Config(
        graph_data=_resolve_path(config_dir, _require_str(raw, "graph_data")),
        seed_data=_resolve_path(config_dir, _require_str(raw, "seed_data")),
        output_dir=output_dir,
        run_log=run_log_name,
        prompt_interactive_retriever=prompt_name,
        prompt_interactive_retriever_path=_resolve_prompt(prompt_name),
        t_max=_require_int(raw, "t_max", minimum=1),
        llm_rollouts_per_seed=_require_int(raw, "llm_rollouts_per_seed", minimum=0),
        random_rollouts_per_seed=_require_int(
            raw, "random_rollouts_per_seed", minimum=0
        ),
        reward_c1=_require_float(raw, "reward_c1"),
        reward_c2=_require_float(raw, "reward_c2"),
        model=_require_str(raw, "model"),
        temperature=_require_float(raw, "temperature"),
        top_p=top_p,
        max_tokens=_require_int(raw, "max_tokens", minimum=1),
        reasoning=_parse_reasoning(raw),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=_parse_random_seed(raw),
        sft_output=output_dir / "sft_steps.jsonl",
        rl_output=output_dir / "rl_steps.jsonl",
        trajectories_output=output_dir / "trajectories.jsonl",
    )
