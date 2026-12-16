"""Load and validate DataFlow quick-run YAML configs."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

REASONING_EFFORTS = ("max", "xhigh", "high", "medium", "low", "minimal", "none")
TEXT_SFT_MODES = ("condor", "seed", "filter")


def _require_str(data: dict[str, Any], key: str) -> str:
    value = data[key]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Config key '{key}' must be a non-empty string")
    return value.strip()


def _optional_str(data: dict[str, Any], key: str) -> str | None:
    value = data[key]
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Config key '{key}' must be a non-empty string or null")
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
        raise ValueError(f"Config key '{key}' must be a boolean")
    return value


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


def _resolve_prompt(name: str, templates: dict[str, str]) -> Path:
    if name not in templates:
        known = ", ".join(sorted(templates))
        raise ValueError(f"Unknown prompt name '{name}'. Known: {known}")
    path = _PROMPTS_DIR / templates[name]
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path


def _validate_keys(raw: dict[str, Any], required: tuple[str, ...]) -> None:
    unknown = set(raw) - set(required)
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    missing = set(required) - set(raw)
    if missing:
        raise ValueError(f"Missing required config keys: {sorted(missing)}")


def _common_llm_fields(raw: dict[str, Any]) -> dict[str, Any]:
    top_p = _require_float(raw, "top_p")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("Config key 'top_p' must be in (0.0, 1.0]")
    return {
        "model": _require_str(raw, "model"),
        "temperature": _require_float(raw, "temperature"),
        "top_p": top_p,
        "max_tokens": _require_int(raw, "max_tokens", minimum=1),
        "reasoning": _require_reasoning(raw, "reasoning"),
        "workers": _require_int(raw, "workers", minimum=1),
        "random_seed": _parse_random_seed(raw),
    }


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return raw


def bind_run_dir(
    output_dir: Path,
    run_log: Path,
    output_files: dict[str, str],
    *,
    timestamp: str | None = None,
) -> tuple[Path, Path, dict[str, Path]]:
    stamp = timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = output_dir / f"run-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    bound = {name: run_dir / filename for name, filename in output_files.items()}
    return run_dir, run_dir / run_log.name, bound


# ---------------------------------------------------------------------------
# KB QA
# ---------------------------------------------------------------------------

KB_QA_PROMPTS: dict[str, str] = {
    "knowledge_cleaner": "knowledge_cleaner.md",
    "multihop_qa": "multihop_qa.md",
    "multihop_qa_system": "multihop_qa_system.md",
}

KB_QA_REQUIRED = (
    "documents",
    "output_dir",
    "run_log",
    "prompt_knowledge_cleaner",
    "prompt_multihop_qa",
    "prompt_multihop_qa_system",
    "chunk_size",
    "chunk_overlap",
    "max_chunks",
    "num_q",
    "model",
    "temperature",
    "top_p",
    "max_tokens",
    "reasoning",
    "workers",
    "random_seed",
)

KB_QA_OUTPUT_FILES = {
    "chunks": "chunks.jsonl",
    "cleaned": "cleaned.jsonl",
    "qa": "qa.jsonl",
    "alpaca": "alpaca.jsonl",
}


@dataclass(frozen=True)
class KbQaConfig:
    documents: Path
    output_dir: Path
    run_log: Path
    prompt_knowledge_cleaner: str
    prompt_knowledge_cleaner_path: Path
    prompt_multihop_qa: str
    prompt_multihop_qa_path: Path
    prompt_multihop_qa_system: str
    prompt_multihop_qa_system_path: Path
    chunk_size: int
    chunk_overlap: int
    max_chunks: int
    num_q: int
    model: str
    temperature: float
    top_p: float
    max_tokens: int
    reasoning: bool | str | int | dict[str, Any] | None
    workers: int
    random_seed: int | None
    output_files: dict[str, Path]


def bind_kb_qa_run_dir(config: KbQaConfig, *, timestamp: str | None = None) -> KbQaConfig:
    run_dir, run_log, files = bind_run_dir(
        config.output_dir, config.run_log, KB_QA_OUTPUT_FILES, timestamp=timestamp
    )
    return replace(config, output_dir=run_dir, run_log=run_log, output_files=files)


def load_kb_qa_config(path: Path) -> KbQaConfig:
    raw = _load_yaml(path)
    _validate_keys(raw, KB_QA_REQUIRED)
    config_dir = path.parent.resolve()
    llm = _common_llm_fields(raw)
    chunk_size = _require_int(raw, "chunk_size", minimum=1)
    chunk_overlap = _require_int(raw, "chunk_overlap", minimum=0)
    if chunk_overlap >= chunk_size:
        raise ValueError("Config key 'chunk_overlap' must be < 'chunk_size'")
    pk = _require_str(raw, "prompt_knowledge_cleaner")
    pm = _require_str(raw, "prompt_multihop_qa")
    ps = _require_str(raw, "prompt_multihop_qa_system")
    return KbQaConfig(
        documents=_resolve_path(config_dir, _require_str(raw, "documents")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        run_log=_require_basename(raw, "run_log"),
        prompt_knowledge_cleaner=pk,
        prompt_knowledge_cleaner_path=_resolve_prompt(pk, KB_QA_PROMPTS),
        prompt_multihop_qa=pm,
        prompt_multihop_qa_path=_resolve_prompt(pm, KB_QA_PROMPTS),
        prompt_multihop_qa_system=ps,
        prompt_multihop_qa_system_path=_resolve_prompt(ps, KB_QA_PROMPTS),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        max_chunks=_require_int(raw, "max_chunks", minimum=1),
        num_q=_require_int(raw, "num_q", minimum=1),
        output_files={},
        **llm,
    )


# ---------------------------------------------------------------------------
# Text SFT
# ---------------------------------------------------------------------------

TEXT_SFT_PROMPTS: dict[str, str] = {
    "condor_question": "condor_question.md",
    "condor_answer": "condor_answer.md",
    "condor_critique": "condor_critique.md",
    "condor_refine": "condor_refine.md",
    "alpagasus": "alpagasus.md",
    "sft_seed": "sft_seed.md",
}

TEXT_SFT_REQUIRED = (
    "mode",
    "documents",
    "corpus",
    "sft_input",
    "condor_tags",
    "condor_topic",
    "condor_domain",
    "condor_theme",
    "condor_task",
    "output_dir",
    "run_log",
    "prompt_condor_question",
    "prompt_condor_answer",
    "prompt_condor_critique",
    "prompt_condor_refine",
    "prompt_alpagasus",
    "prompt_sft_seed",
    "num_samples",
    "use_task_diversity",
    "apply_alpagasus",
    "alpagasus_min_score",
    "alpagasus_max_score",
    "min_instruction_chars",
    "min_output_chars",
    "model",
    "temperature",
    "top_p",
    "max_tokens",
    "reasoning",
    "workers",
    "random_seed",
)

TEXT_SFT_OUTPUT_FILES = {"sft": "sft.jsonl"}


@dataclass(frozen=True)
class TextSftConfig:
    mode: str
    documents: Path
    corpus: Path
    sft_input: Path
    condor_tags: Path
    condor_topic: str | None
    condor_domain: str | None
    condor_theme: str | None
    condor_task: str | None
    output_dir: Path
    run_log: Path
    prompt_condor_question: str
    prompt_condor_question_path: Path
    prompt_condor_answer: str
    prompt_condor_answer_path: Path
    prompt_condor_critique: str
    prompt_condor_critique_path: Path
    prompt_condor_refine: str
    prompt_condor_refine_path: Path
    prompt_alpagasus: str
    prompt_alpagasus_path: Path
    prompt_sft_seed: str
    prompt_sft_seed_path: Path
    num_samples: int
    use_task_diversity: bool
    apply_alpagasus: bool
    alpagasus_min_score: float
    alpagasus_max_score: float
    min_instruction_chars: int
    min_output_chars: int
    model: str
    temperature: float
    top_p: float
    max_tokens: int
    reasoning: bool | str | int | dict[str, Any] | None
    workers: int
    random_seed: int | None
    output_files: dict[str, Path]


def bind_text_sft_run_dir(
    config: TextSftConfig, *, timestamp: str | None = None
) -> TextSftConfig:
    run_dir, run_log, files = bind_run_dir(
        config.output_dir, config.run_log, TEXT_SFT_OUTPUT_FILES, timestamp=timestamp
    )
    return replace(config, output_dir=run_dir, run_log=run_log, output_files=files)


def load_text_sft_config(path: Path) -> TextSftConfig:
    raw = _load_yaml(path)
    _validate_keys(raw, TEXT_SFT_REQUIRED)
    config_dir = path.parent.resolve()
    llm = _common_llm_fields(raw)
    mode = _require_str(raw, "mode").lower()
    if mode not in TEXT_SFT_MODES:
        raise ValueError(f"Config key 'mode' must be one of {TEXT_SFT_MODES}")
    min_score = _require_float(raw, "alpagasus_min_score")
    max_score = _require_float(raw, "alpagasus_max_score")
    if not 0.0 <= min_score <= 5.0 or not 0.0 <= max_score <= 5.0:
        raise ValueError("Alpagasus scores must be in [0.0, 5.0]")
    if min_score > max_score:
        raise ValueError("alpagasus_min_score must be <= alpagasus_max_score")
    prompts = {
        "prompt_condor_question": _require_str(raw, "prompt_condor_question"),
        "prompt_condor_answer": _require_str(raw, "prompt_condor_answer"),
        "prompt_condor_critique": _require_str(raw, "prompt_condor_critique"),
        "prompt_condor_refine": _require_str(raw, "prompt_condor_refine"),
        "prompt_alpagasus": _require_str(raw, "prompt_alpagasus"),
        "prompt_sft_seed": _require_str(raw, "prompt_sft_seed"),
    }
    return TextSftConfig(
        mode=mode,
        documents=_resolve_path(config_dir, _require_str(raw, "documents")),
        corpus=_resolve_path(config_dir, _require_str(raw, "corpus")),
        sft_input=_resolve_path(config_dir, _require_str(raw, "sft_input")),
        condor_tags=_resolve_path(config_dir, _require_str(raw, "condor_tags")),
        condor_topic=_optional_str(raw, "condor_topic"),
        condor_domain=_optional_str(raw, "condor_domain"),
        condor_theme=_optional_str(raw, "condor_theme"),
        condor_task=_optional_str(raw, "condor_task"),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        run_log=_require_basename(raw, "run_log"),
        prompt_condor_question=prompts["prompt_condor_question"],
        prompt_condor_question_path=_resolve_prompt(
            prompts["prompt_condor_question"], TEXT_SFT_PROMPTS
        ),
        prompt_condor_answer=prompts["prompt_condor_answer"],
        prompt_condor_answer_path=_resolve_prompt(
            prompts["prompt_condor_answer"], TEXT_SFT_PROMPTS
        ),
        prompt_condor_critique=prompts["prompt_condor_critique"],
        prompt_condor_critique_path=_resolve_prompt(
            prompts["prompt_condor_critique"], TEXT_SFT_PROMPTS
        ),
        prompt_condor_refine=prompts["prompt_condor_refine"],
        prompt_condor_refine_path=_resolve_prompt(
            prompts["prompt_condor_refine"], TEXT_SFT_PROMPTS
        ),
        prompt_alpagasus=prompts["prompt_alpagasus"],
        prompt_alpagasus_path=_resolve_prompt(
            prompts["prompt_alpagasus"], TEXT_SFT_PROMPTS
        ),
        prompt_sft_seed=prompts["prompt_sft_seed"],
        prompt_sft_seed_path=_resolve_prompt(
            prompts["prompt_sft_seed"], TEXT_SFT_PROMPTS
        ),
        num_samples=_require_int(raw, "num_samples", minimum=3),
        use_task_diversity=_require_bool(raw, "use_task_diversity"),
        apply_alpagasus=_require_bool(raw, "apply_alpagasus"),
        alpagasus_min_score=min_score,
        alpagasus_max_score=max_score,
        min_instruction_chars=_require_int(raw, "min_instruction_chars", minimum=0),
        min_output_chars=_require_int(raw, "min_output_chars", minimum=0),
        output_files={},
        **llm,
    )


# ---------------------------------------------------------------------------
# Reasoning
# ---------------------------------------------------------------------------

REASONING_PROMPTS: dict[str, str] = {
    "math_difficulty": "math_difficulty.md",
    "math_category": "math_category.md",
    "math_answer": "math_answer.md",
}

REASONING_REQUIRED = (
    "math_qa",
    "output_dir",
    "run_log",
    "prompt_math_difficulty",
    "prompt_math_category",
    "prompt_math_answer",
    "require_gt_match",
    "model",
    "temperature",
    "top_p",
    "max_tokens",
    "reasoning",
    "workers",
    "random_seed",
)

REASONING_OUTPUT_FILES = {"enhanced": "enhanced.jsonl"}


@dataclass(frozen=True)
class ReasoningConfig:
    math_qa: Path
    output_dir: Path
    run_log: Path
    prompt_math_difficulty: str
    prompt_math_difficulty_path: Path
    prompt_math_category: str
    prompt_math_category_path: Path
    prompt_math_answer: str
    prompt_math_answer_path: Path
    require_gt_match: bool
    model: str
    temperature: float
    top_p: float
    max_tokens: int
    reasoning: bool | str | int | dict[str, Any] | None
    workers: int
    random_seed: int | None
    output_files: dict[str, Path]


def bind_reasoning_run_dir(
    config: ReasoningConfig, *, timestamp: str | None = None
) -> ReasoningConfig:
    run_dir, run_log, files = bind_run_dir(
        config.output_dir, config.run_log, REASONING_OUTPUT_FILES, timestamp=timestamp
    )
    return replace(config, output_dir=run_dir, run_log=run_log, output_files=files)


def load_reasoning_config(path: Path) -> ReasoningConfig:
    raw = _load_yaml(path)
    _validate_keys(raw, REASONING_REQUIRED)
    config_dir = path.parent.resolve()
    llm = _common_llm_fields(raw)
    pd_ = _require_str(raw, "prompt_math_difficulty")
    pc = _require_str(raw, "prompt_math_category")
    pa = _require_str(raw, "prompt_math_answer")
    return ReasoningConfig(
        math_qa=_resolve_path(config_dir, _require_str(raw, "math_qa")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        run_log=_require_basename(raw, "run_log"),
        prompt_math_difficulty=pd_,
        prompt_math_difficulty_path=_resolve_prompt(pd_, REASONING_PROMPTS),
        prompt_math_category=pc,
        prompt_math_category_path=_resolve_prompt(pc, REASONING_PROMPTS),
        prompt_math_answer=pa,
        prompt_math_answer_path=_resolve_prompt(pa, REASONING_PROMPTS),
        require_gt_match=_require_bool(raw, "require_gt_match"),
        output_files={},
        **llm,
    )


# ---------------------------------------------------------------------------
# Text2SQL
# ---------------------------------------------------------------------------

TEXT2SQL_PROMPTS: dict[str, str] = {
    "text2sql_prompt": "text2sql_prompt.md",
    "text2sql_cot": "text2sql_cot.md",
}

TEXT2SQL_REQUIRED = (
    "seed",
    "output_dir",
    "run_log",
    "prompt_text2sql_prompt",
    "prompt_text2sql_cot",
    "db_engine",
    "model",
    "temperature",
    "top_p",
    "max_tokens",
    "reasoning",
    "workers",
    "random_seed",
)

TEXT2SQL_OUTPUT_FILES = {"text2sql": "text2sql.jsonl"}


@dataclass(frozen=True)
class Text2SqlConfig:
    seed: Path
    output_dir: Path
    run_log: Path
    prompt_text2sql_prompt: str
    prompt_text2sql_prompt_path: Path
    prompt_text2sql_cot: str
    prompt_text2sql_cot_path: Path
    db_engine: str
    model: str
    temperature: float
    top_p: float
    max_tokens: int
    reasoning: bool | str | int | dict[str, Any] | None
    workers: int
    random_seed: int | None
    output_files: dict[str, Path]


def bind_text2sql_run_dir(
    config: Text2SqlConfig, *, timestamp: str | None = None
) -> Text2SqlConfig:
    run_dir, run_log, files = bind_run_dir(
        config.output_dir, config.run_log, TEXT2SQL_OUTPUT_FILES, timestamp=timestamp
    )
    return replace(config, output_dir=run_dir, run_log=run_log, output_files=files)


def load_text2sql_config(path: Path) -> Text2SqlConfig:
    raw = _load_yaml(path)
    _validate_keys(raw, TEXT2SQL_REQUIRED)
    config_dir = path.parent.resolve()
    llm = _common_llm_fields(raw)
    pp = _require_str(raw, "prompt_text2sql_prompt")
    pc = _require_str(raw, "prompt_text2sql_cot")
    return Text2SqlConfig(
        seed=_resolve_path(config_dir, _require_str(raw, "seed")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        run_log=_require_basename(raw, "run_log"),
        prompt_text2sql_prompt=pp,
        prompt_text2sql_prompt_path=_resolve_prompt(pp, TEXT2SQL_PROMPTS),
        prompt_text2sql_cot=pc,
        prompt_text2sql_cot_path=_resolve_prompt(pc, TEXT2SQL_PROMPTS),
        db_engine=_require_str(raw, "db_engine"),
        output_files={},
        **llm,
    )


# ---------------------------------------------------------------------------
# Agentic RAG
# ---------------------------------------------------------------------------

AGENTIC_RAG_PROMPTS: dict[str, str] = {
    "rag_identifier": "rag_identifier.md",
    "rag_conclusion": "rag_conclusion.md",
    "rag_question": "rag_question.md",
    "rag_clean_qa": "rag_clean_qa.md",
    "rag_answer": "rag_answer.md",
    "rag_recall_score": "rag_recall_score.md",
    "rag_golden_doc_answer": "rag_golden_doc_answer.md",
}

AGENTIC_RAG_REQUIRED = (
    "rag_docs",
    "output_dir",
    "run_log",
    "prompt_rag_identifier",
    "prompt_rag_conclusion",
    "prompt_rag_question",
    "prompt_rag_clean_qa",
    "prompt_rag_answer",
    "prompt_rag_recall_score",
    "prompt_rag_golden_doc_answer",
    "max_question",
    "max_per_task",
    "compute_token_f1",
    "model",
    "temperature",
    "top_p",
    "max_tokens",
    "reasoning",
    "workers",
    "random_seed",
)

AGENTIC_RAG_OUTPUT_FILES = {"agentic_qa": "agentic_qa.jsonl"}


@dataclass(frozen=True)
class AgenticRagConfig:
    rag_docs: Path
    output_dir: Path
    run_log: Path
    prompt_rag_identifier: str
    prompt_rag_identifier_path: Path
    prompt_rag_conclusion: str
    prompt_rag_conclusion_path: Path
    prompt_rag_question: str
    prompt_rag_question_path: Path
    prompt_rag_clean_qa: str
    prompt_rag_clean_qa_path: Path
    prompt_rag_answer: str
    prompt_rag_answer_path: Path
    prompt_rag_recall_score: str
    prompt_rag_recall_score_path: Path
    prompt_rag_golden_doc_answer: str
    prompt_rag_golden_doc_answer_path: Path
    max_question: int
    max_per_task: int
    compute_token_f1: bool
    model: str
    temperature: float
    top_p: float
    max_tokens: int
    reasoning: bool | str | int | dict[str, Any] | None
    workers: int
    random_seed: int | None
    output_files: dict[str, Path]


def bind_agentic_rag_run_dir(
    config: AgenticRagConfig, *, timestamp: str | None = None
) -> AgenticRagConfig:
    run_dir, run_log, files = bind_run_dir(
        config.output_dir, config.run_log, AGENTIC_RAG_OUTPUT_FILES, timestamp=timestamp
    )
    return replace(config, output_dir=run_dir, run_log=run_log, output_files=files)


def load_agentic_rag_config(path: Path) -> AgenticRagConfig:
    raw = _load_yaml(path)
    _validate_keys(raw, AGENTIC_RAG_REQUIRED)
    config_dir = path.parent.resolve()
    llm = _common_llm_fields(raw)
    names = {
        key: _require_str(raw, key)
        for key in (
            "prompt_rag_identifier",
            "prompt_rag_conclusion",
            "prompt_rag_question",
            "prompt_rag_clean_qa",
            "prompt_rag_answer",
            "prompt_rag_recall_score",
            "prompt_rag_golden_doc_answer",
        )
    }
    return AgenticRagConfig(
        rag_docs=_resolve_path(config_dir, _require_str(raw, "rag_docs")),
        output_dir=_resolve_path(config_dir, _require_str(raw, "output_dir")),
        run_log=_require_basename(raw, "run_log"),
        prompt_rag_identifier=names["prompt_rag_identifier"],
        prompt_rag_identifier_path=_resolve_prompt(
            names["prompt_rag_identifier"], AGENTIC_RAG_PROMPTS
        ),
        prompt_rag_conclusion=names["prompt_rag_conclusion"],
        prompt_rag_conclusion_path=_resolve_prompt(
            names["prompt_rag_conclusion"], AGENTIC_RAG_PROMPTS
        ),
        prompt_rag_question=names["prompt_rag_question"],
        prompt_rag_question_path=_resolve_prompt(
            names["prompt_rag_question"], AGENTIC_RAG_PROMPTS
        ),
        prompt_rag_clean_qa=names["prompt_rag_clean_qa"],
        prompt_rag_clean_qa_path=_resolve_prompt(
            names["prompt_rag_clean_qa"], AGENTIC_RAG_PROMPTS
        ),
        prompt_rag_answer=names["prompt_rag_answer"],
        prompt_rag_answer_path=_resolve_prompt(
            names["prompt_rag_answer"], AGENTIC_RAG_PROMPTS
        ),
        prompt_rag_recall_score=names["prompt_rag_recall_score"],
        prompt_rag_recall_score_path=_resolve_prompt(
            names["prompt_rag_recall_score"], AGENTIC_RAG_PROMPTS
        ),
        prompt_rag_golden_doc_answer=names["prompt_rag_golden_doc_answer"],
        prompt_rag_golden_doc_answer_path=_resolve_prompt(
            names["prompt_rag_golden_doc_answer"], AGENTIC_RAG_PROMPTS
        ),
        max_question=_require_int(raw, "max_question", minimum=1),
        max_per_task=_require_int(raw, "max_per_task", minimum=1),
        compute_token_f1=_require_bool(raw, "compute_token_f1"),
        output_files={},
        **llm,
    )
