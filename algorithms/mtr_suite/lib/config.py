"""Load and validate MTR-Suite configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "query_wo_history": "query_wo_history.md",
    "query_w_history": "query_w_history.md",
    "response": "response.md",
    "humanize": "humanize.md",
    "quality_edu": "quality_edu.md",
}

REQUIRED_KEYS = (
    "corpus",
    "output_dir",
    "dialogues_output",
    "samples_output",
    "run_log",
    "prompt_query_wo_history",
    "prompt_query_w_history",
    "prompt_response",
    "prompt_humanize",
    "prompt_quality_edu",
    "chunk_size",
    "min_chunk_chars",
    "dedup_method",
    "dedup_jaccard_threshold",
    "minhash_num_perm",
    "min_quality",
    "min_edu_score",
    "cluster_size",
    "max_clusters",
    "docs_per_query",
    "num_turns",
    "switch_ratio",
    "min_response_chars",
    "model",
    "embedding_model",
    "quality_model",
    "temperature",
    "top_p",
    "max_tokens",
    "humanize_max_tokens",
    "quality_max_tokens",
    "reasoning",
    "workers",
    "random_seed",
)

ALLOWED_KEYS = REQUIRED_KEYS

REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")
DEDUP_METHODS = ("jaccard", "minhash_lsh")


@dataclass(frozen=True)
class MtrSuiteConfig:
    corpus: Path
    output_dir: Path
    dialogues_output: Path
    samples_output: Path
    run_log: Path
    prompt_query_wo_history: str
    prompt_query_wo_history_path: Path
    prompt_query_w_history: str
    prompt_query_w_history_path: Path
    prompt_response: str
    prompt_response_path: Path
    prompt_humanize: str
    prompt_humanize_path: Path
    prompt_quality_edu: str
    prompt_quality_edu_path: Path
    chunk_size: int
    min_chunk_chars: int
    dedup_method: str
    dedup_jaccard_threshold: float
    minhash_num_perm: int
    min_quality: str
    min_edu_score: int
    cluster_size: int
    max_clusters: int
    docs_per_query: int
    num_turns: int
    switch_ratio: float
    min_response_chars: int
    model: str
    embedding_model: str
    quality_model: str
    temperature: float
    top_p: float
    max_tokens: int
    humanize_max_tokens: int
    quality_max_tokens: int
    reasoning: bool | str | int | dict[str, Any] | None
    workers: int
    random_seed: int | None


def _load_yaml_mapping(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a YAML mapping: {config_path}")
    return raw


def _validate_keys(raw: dict[str, Any]) -> None:
    missing = [key for key in REQUIRED_KEYS if key not in raw]
    if missing:
        raise ValueError(f"Missing required config key(s): {', '.join(missing)}")
    extra = [key for key in raw if key not in ALLOWED_KEYS]
    if extra:
        raise ValueError(f"Unknown config key(s): {', '.join(extra)}")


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


def bind_run_output_dir(
    config: MtrSuiteConfig,
    *,
    timestamp: str | None = None,
) -> MtrSuiteConfig:
    """Create ``output_dir/run-<timestamp>/`` and point output paths inside it."""
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        dialogues_output=run_dir / config.dialogues_output.name,
        samples_output=run_dir / config.samples_output.name,
        run_log=run_dir / config.run_log.name,
    )


def load_config(config_path: Path) -> MtrSuiteConfig:
    config_path = config_path.resolve()
    raw = _load_yaml_mapping(config_path)
    _validate_keys(raw)
    config_dir = config_path.parent

    prompt_q0 = _require_str(raw, "prompt_query_wo_history")
    prompt_qh = _require_str(raw, "prompt_query_w_history")
    prompt_resp = _require_str(raw, "prompt_response")
    prompt_hum = _require_str(raw, "prompt_humanize")
    prompt_qe = _require_str(raw, "prompt_quality_edu")

    cluster_size = _require_int(raw, "cluster_size", minimum=2)
    docs_per_query = _require_int(raw, "docs_per_query", minimum=2)
    if docs_per_query > cluster_size:
        raise ValueError("docs_per_query cannot exceed cluster_size")

    switch_ratio = _require_float(raw, "switch_ratio")
    if switch_ratio < 0.0 or switch_ratio > 1.0:
        raise ValueError("Config key 'switch_ratio' must be in [0, 1]")

    dedup_method = _require_str(raw, "dedup_method")
    if dedup_method not in DEDUP_METHODS:
        raise ValueError(
            "Config key 'dedup_method' must be one of: " + ", ".join(DEDUP_METHODS)
        )

    dedup = _require_float(raw, "dedup_jaccard_threshold")
    if dedup < 0.0 or dedup > 1.0:
        raise ValueError("Config key 'dedup_jaccard_threshold' must be in [0, 1]")

    minhash_num_perm = _require_int(raw, "minhash_num_perm", minimum=16)

    min_quality = _require_str(raw, "min_quality")
    if min_quality not in ("Low", "Medium", "High"):
        raise ValueError("Config key 'min_quality' must be one of: Low, Medium, High")

    min_edu_score = _require_int(raw, "min_edu_score", minimum=0)
    if min_edu_score > 5:
        raise ValueError("Config key 'min_edu_score' must be in [0, 5]")

    return MtrSuiteConfig(
        corpus=_resolve_path(config_dir, _require_str(raw, "corpus")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        dialogues_output=_require_basename(raw, "dialogues_output"),
        samples_output=_require_basename(raw, "samples_output"),
        run_log=_require_basename(raw, "run_log"),
        prompt_query_wo_history=prompt_q0,
        prompt_query_wo_history_path=_resolve_prompt(prompt_q0),
        prompt_query_w_history=prompt_qh,
        prompt_query_w_history_path=_resolve_prompt(prompt_qh),
        prompt_response=prompt_resp,
        prompt_response_path=_resolve_prompt(prompt_resp),
        prompt_humanize=prompt_hum,
        prompt_humanize_path=_resolve_prompt(prompt_hum),
        prompt_quality_edu=prompt_qe,
        prompt_quality_edu_path=_resolve_prompt(prompt_qe),
        chunk_size=_require_int(raw, "chunk_size", minimum=64),
        min_chunk_chars=_require_int(raw, "min_chunk_chars", minimum=1),
        dedup_method=dedup_method,
        dedup_jaccard_threshold=dedup,
        minhash_num_perm=minhash_num_perm,
        min_quality=min_quality,
        min_edu_score=min_edu_score,
        cluster_size=cluster_size,
        max_clusters=_require_int(raw, "max_clusters", minimum=1),
        docs_per_query=docs_per_query,
        num_turns=_require_int(raw, "num_turns", minimum=1),
        switch_ratio=switch_ratio,
        min_response_chars=_require_int(raw, "min_response_chars", minimum=1),
        model=_require_str(raw, "model"),
        embedding_model=_require_str(raw, "embedding_model"),
        quality_model=_require_str(raw, "quality_model"),
        temperature=_require_float(raw, "temperature"),
        top_p=_require_float(raw, "top_p"),
        max_tokens=_require_int(raw, "max_tokens", minimum=1),
        humanize_max_tokens=_require_int(raw, "humanize_max_tokens", minimum=1),
        quality_max_tokens=_require_int(raw, "quality_max_tokens", minimum=1),
        reasoning=_parse_reasoning(raw),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=_parse_random_seed(raw),
    )
