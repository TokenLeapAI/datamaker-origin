"""Load and validate HopWeaver configuration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

PROMPT_TEMPLATES: dict[str, str] = {
    "entity_extraction": "entity_extraction.md",
    "sub_question": "sub_question.md",
    "multi_hop_synthesis": "multi_hop_synthesis.md",
    "bridge_polisher": "bridge_polisher.md",
    "compare_entity_extraction": "compare_entity_extraction.md",
    "compare_entity_filter": "compare_entity_filter.md",
    "compare_query_generator": "compare_query_generator.md",
    "compare_question_builder": "compare_question_builder.md",
    "comparison_polisher": "comparison_polisher.md",
}

REQUIRED_KEYS = (
    "corpus",
    "output_dir",
    "bridge_output",
    "comparison_output",
    "run_log",
    "prompt_entity_extraction",
    "prompt_sub_question",
    "prompt_multi_hop_synthesis",
    "prompt_bridge_polisher",
    "prompt_compare_entity_extraction",
    "prompt_compare_entity_filter",
    "prompt_compare_query_generator",
    "prompt_compare_question_builder",
    "prompt_comparison_polisher",
    "bridge_count",
    "comparison_count",
    "max_attempts_multiplier",
    "min_doc_chars",
    "retrieval_topk",
    "retrieval_candidate_multiplier",
    "retriever_type",
    "retrieval_backend",
    "embedding_model",
    "faiss_index",
    "faiss_ids",
    "faiss_embeddings",
    "encode_batch_size",
    "encode_max_chars",
    "encode_device",
    "lambda1",
    "lambda2",
    "lambda3",
    "entity_threshold",
    "attribute_threshold",
    "model",
    "temperature",
    "max_tokens",
    "top_p",
    "reasoning",
    "workers",
    "random_seed",
    "max_llm_retries",
)

ALLOWED_KEYS = REQUIRED_KEYS
RETRIEVER_TYPES = ("standard", "diverse", "rerank")
RETRIEVAL_BACKENDS = ("tfidf", "dense")
ENCODE_DEVICES = ("auto", "cpu", "cuda", "mps")
REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")
NONE_PATH_TOKENS = {"", "none", "null", "~"}


@dataclass(frozen=True)
class HopWeaverConfig:
    corpus: Path
    output_dir: Path
    bridge_output: Path
    comparison_output: Path
    run_log: Path
    prompt_entity_extraction: str
    prompt_entity_extraction_path: Path
    prompt_sub_question: str
    prompt_sub_question_path: Path
    prompt_multi_hop_synthesis: str
    prompt_multi_hop_synthesis_path: Path
    prompt_bridge_polisher: str
    prompt_bridge_polisher_path: Path
    prompt_compare_entity_extraction: str
    prompt_compare_entity_extraction_path: Path
    prompt_compare_entity_filter: str
    prompt_compare_entity_filter_path: Path
    prompt_compare_query_generator: str
    prompt_compare_query_generator_path: Path
    prompt_compare_question_builder: str
    prompt_compare_question_builder_path: Path
    prompt_comparison_polisher: str
    prompt_comparison_polisher_path: Path
    bridge_count: int
    comparison_count: int
    max_attempts_multiplier: int
    min_doc_chars: int
    retrieval_topk: int
    retrieval_candidate_multiplier: int
    retriever_type: str
    retrieval_backend: str
    embedding_model: str
    faiss_index: Path | None
    faiss_ids: Path | None
    faiss_embeddings: Path | None
    encode_batch_size: int
    encode_max_chars: int
    encode_device: str
    lambda1: float
    lambda2: float
    lambda3: float
    entity_threshold: int
    attribute_threshold: int
    model: str
    temperature: float
    max_tokens: int
    top_p: float
    reasoning: bool | str | int | dict[str, Any] | None
    workers: int
    random_seed: int | None
    max_llm_retries: int


def _load_yaml_mapping(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a YAML mapping: {config_path}")
    return raw


def _validate_keys(
    raw: dict[str, Any],
    *,
    required: tuple[str, ...],
    allowed: tuple[str, ...],
) -> None:
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"Missing required config key(s): {', '.join(missing)}")
    extra = [key for key in raw if key not in allowed]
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


def _resolve_optional_path(config_dir: Path, value: Any) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("Optional path value must be a string or null")
    cleaned = value.strip()
    if cleaned.lower() in NONE_PATH_TOKENS:
        return None
    return _resolve_path(config_dir, cleaned)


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
    config: HopWeaverConfig,
    *,
    timestamp: str | None = None,
) -> HopWeaverConfig:
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        output_dir=run_dir,
        bridge_output=run_dir / config.bridge_output.name,
        comparison_output=run_dir / config.comparison_output.name,
        run_log=run_dir / config.run_log.name,
    )


def load_config(config_path: Path) -> HopWeaverConfig:
    config_path = config_path.resolve()
    raw = _load_yaml_mapping(config_path)
    _validate_keys(raw, required=REQUIRED_KEYS, allowed=ALLOWED_KEYS)
    config_dir = config_path.parent

    retriever_type = _require_str(raw, "retriever_type")
    if retriever_type not in RETRIEVER_TYPES:
        raise ValueError(
            f"Config key 'retriever_type' must be one of: {', '.join(RETRIEVER_TYPES)}"
        )

    retrieval_backend = _require_str(raw, "retrieval_backend")
    if retrieval_backend not in RETRIEVAL_BACKENDS:
        raise ValueError(
            "Config key 'retrieval_backend' must be one of: "
            + ", ".join(RETRIEVAL_BACKENDS)
        )

    encode_device = _require_str(raw, "encode_device")
    if encode_device not in ENCODE_DEVICES:
        raise ValueError(
            "Config key 'encode_device' must be one of: " + ", ".join(ENCODE_DEVICES)
        )

    embedding_model = _require_str(raw, "embedding_model")
    faiss_index = _resolve_optional_path(config_dir, raw["faiss_index"])
    faiss_ids = _resolve_optional_path(config_dir, raw["faiss_ids"])
    faiss_embeddings = _resolve_optional_path(config_dir, raw["faiss_embeddings"])
    if retrieval_backend == "dense":
        if embedding_model.lower() in NONE_PATH_TOKENS:
            raise ValueError(
                "Config key 'embedding_model' is required when retrieval_backend=dense"
            )
        if faiss_index is None or faiss_ids is None:
            raise ValueError(
                "Config keys 'faiss_index' and 'faiss_ids' are required when "
                "retrieval_backend=dense"
            )

    prompts = {
        key: _require_str(raw, key)
        for key in (
            "prompt_entity_extraction",
            "prompt_sub_question",
            "prompt_multi_hop_synthesis",
            "prompt_bridge_polisher",
            "prompt_compare_entity_extraction",
            "prompt_compare_entity_filter",
            "prompt_compare_query_generator",
            "prompt_compare_question_builder",
            "prompt_comparison_polisher",
        )
    }

    return HopWeaverConfig(
        corpus=_resolve_path(config_dir, _require_str(raw, "corpus")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        bridge_output=_require_basename(raw, "bridge_output"),
        comparison_output=_require_basename(raw, "comparison_output"),
        run_log=_require_basename(raw, "run_log"),
        prompt_entity_extraction=prompts["prompt_entity_extraction"],
        prompt_entity_extraction_path=_resolve_prompt(
            prompts["prompt_entity_extraction"]
        ),
        prompt_sub_question=prompts["prompt_sub_question"],
        prompt_sub_question_path=_resolve_prompt(prompts["prompt_sub_question"]),
        prompt_multi_hop_synthesis=prompts["prompt_multi_hop_synthesis"],
        prompt_multi_hop_synthesis_path=_resolve_prompt(
            prompts["prompt_multi_hop_synthesis"]
        ),
        prompt_bridge_polisher=prompts["prompt_bridge_polisher"],
        prompt_bridge_polisher_path=_resolve_prompt(prompts["prompt_bridge_polisher"]),
        prompt_compare_entity_extraction=prompts["prompt_compare_entity_extraction"],
        prompt_compare_entity_extraction_path=_resolve_prompt(
            prompts["prompt_compare_entity_extraction"]
        ),
        prompt_compare_entity_filter=prompts["prompt_compare_entity_filter"],
        prompt_compare_entity_filter_path=_resolve_prompt(
            prompts["prompt_compare_entity_filter"]
        ),
        prompt_compare_query_generator=prompts["prompt_compare_query_generator"],
        prompt_compare_query_generator_path=_resolve_prompt(
            prompts["prompt_compare_query_generator"]
        ),
        prompt_compare_question_builder=prompts["prompt_compare_question_builder"],
        prompt_compare_question_builder_path=_resolve_prompt(
            prompts["prompt_compare_question_builder"]
        ),
        prompt_comparison_polisher=prompts["prompt_comparison_polisher"],
        prompt_comparison_polisher_path=_resolve_prompt(
            prompts["prompt_comparison_polisher"]
        ),
        bridge_count=_require_int(raw, "bridge_count", minimum=0),
        comparison_count=_require_int(raw, "comparison_count", minimum=0),
        max_attempts_multiplier=_require_int(raw, "max_attempts_multiplier", minimum=1),
        min_doc_chars=_require_int(raw, "min_doc_chars", minimum=1),
        retrieval_topk=_require_int(raw, "retrieval_topk", minimum=1),
        retrieval_candidate_multiplier=_require_int(
            raw, "retrieval_candidate_multiplier", minimum=1
        ),
        retriever_type=retriever_type,
        retrieval_backend=retrieval_backend,
        embedding_model=embedding_model,
        faiss_index=faiss_index,
        faiss_ids=faiss_ids,
        faiss_embeddings=faiss_embeddings,
        encode_batch_size=_require_int(raw, "encode_batch_size", minimum=1),
        encode_max_chars=_require_int(raw, "encode_max_chars", minimum=1),
        encode_device=encode_device,
        lambda1=_require_float(raw, "lambda1"),
        lambda2=_require_float(raw, "lambda2"),
        lambda3=_require_float(raw, "lambda3"),
        entity_threshold=_require_int(raw, "entity_threshold", minimum=1),
        attribute_threshold=_require_int(raw, "attribute_threshold", minimum=1),
        model=_require_str(raw, "model"),
        temperature=_require_float(raw, "temperature"),
        max_tokens=_require_int(raw, "max_tokens", minimum=1),
        top_p=_require_float(raw, "top_p"),
        reasoning=_parse_reasoning(raw),
        workers=_require_int(raw, "workers", minimum=1),
        random_seed=_parse_random_seed(raw),
        max_llm_retries=_require_int(raw, "max_llm_retries", minimum=1),
    )
