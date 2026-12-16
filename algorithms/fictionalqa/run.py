#!/usr/bin/env python3
"""FictionalQA: hierarchical fictional document + QA synthesis (minimal quick run)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path
from typing import Any

from openai import OpenAI

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.config import FictionalQAConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.io_utils import load_json, write_json, write_jsonl  # noqa: E402
from lib.stages import (  # noqa: E402
    filter_infeasible_qa,
    generate_fict_qa,
    generate_fictions,
    generate_fictsheets,
    generate_mcqs,
    generate_seeds,
    grade_answers,
    preview_text,
    text_stats,
)

logger = logging.getLogger(__name__)

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
FILE_LOG_LEVEL = "DEBUG"
DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_REASONING_EFFORTS = frozenset({"low", "medium", "high", "minimal", "none"})

# Intermediate artifacts written under the run dir (fixed names; not config keys).
INSPIRATION_SNAPSHOT_NAME = "inspiration_words_snapshot.json"
SEED_RAW_NAME = "seed_raw.jsonl"
FICTSHEET_RAW_NAME = "fictsheet_raw.jsonl"
FICTION_RAW_NAME = "fiction_raw.jsonl"
FICT_QA_RAW_NAME = "fict_qa_raw.jsonl"
BLIND_GRADE_RAW_NAME = "blind_grade_raw.jsonl"
INFORMED_GRADE_RAW_NAME = "informed_grade_raw.jsonl"
FILTER_DECISIONS_NAME = "filter_decisions.jsonl"
MCQ_RAW_NAME = "mcq_raw.jsonl"
RUN_SUMMARY_NAME = "run_summary.json"


def setup_logging(config: FictionalQAConfig) -> Path:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    file_log_path = config.run_log
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, LOG_LEVEL.upper()))
    console_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root.addHandler(console_handler)

    file_handler = logging.FileHandler(file_log_path, mode="w", encoding="utf-8")
    file_handler.setLevel(getattr(logging, FILE_LOG_LEVEL.upper()))
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root.addHandler(file_handler)
    return file_log_path


def _resolve_api_key() -> str:
    value = os.environ.get("OPENAI_API_KEY", "").strip()
    if value:
        return value
    raise RuntimeError("Set OPENAI_API_KEY before running.")


def _resolve_base_url() -> str:
    value = os.environ.get("OPENAI_BASE_URL", "").strip()
    return value or DEFAULT_OPENAI_BASE_URL


def _uses_openrouter_reasoning(base_url: str | None) -> bool:
    if not base_url:
        return False
    return "openrouter.ai" in base_url.lower()


def make_client() -> OpenAI:
    return OpenAI(api_key=_resolve_api_key(), base_url=_resolve_base_url())


def normalize_openrouter_reasoning(
    reasoning: Any,
) -> dict[str, Any] | None:
    """Normalize YAML reasoning values to OpenRouter's reasoning object."""
    if reasoning is None:
        return None
    if isinstance(reasoning, bool):
        return {"enabled": True} if reasoning else {"effort": "none"}
    if isinstance(reasoning, int):
        if reasoning < 0:
            raise ValueError("reasoning max_tokens must be non-negative")
        return {"max_tokens": reasoning}
    if isinstance(reasoning, str):
        return {"effort": reasoning}
    if isinstance(reasoning, dict):
        return reasoning
    raise TypeError(
        "reasoning must be bool, effort str, max_tokens int, dict, or null, "
        f"got {type(reasoning).__name__}"
    )


def normalize_openai_reasoning_effort(reasoning: Any) -> str | None:
    """Map YAML reasoning values onto OpenAI's reasoning_effort when possible."""
    if reasoning is None:
        return None
    if isinstance(reasoning, bool):
        return None if reasoning else "none"
    if isinstance(reasoning, int):
        logger.warning(
            "Ignoring integer reasoning budget (%s); OpenAI uses reasoning_effort, "
            "not max_tokens. Prefer an effort string or use OpenRouter.",
            reasoning,
        )
        return None
    if isinstance(reasoning, str):
        if reasoning in OPENAI_REASONING_EFFORTS:
            return reasoning
        logger.warning(
            "Ignoring unsupported OpenAI reasoning_effort %r; "
            "supported: %s",
            reasoning,
            ", ".join(sorted(OPENAI_REASONING_EFFORTS)),
        )
        return None
    if isinstance(reasoning, dict):
        effort = reasoning.get("effort")
        if isinstance(effort, str) and effort in OPENAI_REASONING_EFFORTS:
            return effort
        if "max_tokens" in reasoning:
            logger.warning(
                "Ignoring reasoning.max_tokens on OpenAI-compatible endpoint; "
                "use effort or switch to OpenRouter."
            )
        return None
    raise TypeError(
        "reasoning must be bool, effort str, max_tokens int, dict, or null, "
        f"got {type(reasoning).__name__}"
    )


def log_llm_io(kind: str, prompt_name: str, text: str, *, enabled: bool) -> None:
    if not enabled:
        return
    stage = prompt_name.upper()
    logger.info("=== %s %s BEGIN ===\n%s\n=== %s %s END ===", stage, kind, text, stage, kind)


def build_chat(
    client: OpenAI,
    config: FictionalQAConfig,
    *,
    print_llm_io: bool,
) -> Any:
    def chat(
        user_prompt: str,
        *,
        system: str | None = None,
        temperature: float,
        max_tokens: int,
        stage: str,
    ) -> str:
        log_llm_io(
            "PROMPT",
            stage,
            f"SYSTEM:\n{system or ''}\n\nUSER:\n{user_prompt}",
            enabled=print_llm_io,
        )
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user_prompt})
        kwargs: dict[str, Any] = {
            "model": config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        base_url = str(getattr(client, "base_url", "") or "")
        if _uses_openrouter_reasoning(base_url):
            reasoning_payload = normalize_openrouter_reasoning(config.reasoning)
            if reasoning_payload is not None:
                kwargs["extra_body"] = {"reasoning": reasoning_payload}
        else:
            effort = normalize_openai_reasoning_effort(config.reasoning)
            if effort is not None:
                kwargs["reasoning_effort"] = effort

        response = client.chat.completions.create(**kwargs)
        text = ""
        if response.choices:
            message = response.choices[0].message
            text = (message.content if message is not None else None) or ""
        log_llm_io("RESPONSE", stage, text, enabled=print_llm_io)
        return text

    return chat


def build_completion_rows(filtered_qa: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in filtered_qa:
        rows.append(
            {
                "id": row["question_id"],
                "prompt": row["question"],
                "completion": row["natural_answer"],
                "event_id": row["event_id"],
                "fiction_id": row["fiction_id"],
            }
        )
    return rows


def _write_intermediate(path: Path, rows: list[dict[str, Any]], *, label: str) -> None:
    write_jsonl(path, rows)
    ok = sum(1 for row in rows if row.get("ok") is True)
    has_ok = any("ok" in row for row in rows)
    if has_ok:
        logger.info("intermediate %s: %s (%d rows; ok=%d)", label, path.name, len(rows), ok)
    else:
        logger.info("intermediate %s: %s (%d rows)", label, path.name, len(rows))


def run_pipeline(config: FictionalQAConfig, *, print_llm_io: bool) -> dict[str, Any]:
    if not config.inspiration_words.exists():
        raise FileNotFoundError(f"inspiration words not found: {config.inspiration_words}")
    word_bank_raw = load_json(config.inspiration_words)
    if not isinstance(word_bank_raw, list) or not all(isinstance(w, str) for w in word_bank_raw):
        raise ValueError("inspiration_words must be a JSON list of strings")
    word_bank = [w.strip() for w in word_bank_raw if w.strip()]

    inspiration_snapshot = {
        "path": str(config.inspiration_words),
        "bank_size": len(word_bank),
        "sample_preview": word_bank[:20],
        "n_inspiration_words": config.n_inspiration_words,
        "year_range": [config.year_min, config.year_max],
    }
    write_json(config.output_dir / INSPIRATION_SNAPSHOT_NAME, inspiration_snapshot)
    logger.info(
        "inspiration bank size=%d sample=%s years=%s..%s",
        len(word_bank),
        word_bank[:8],
        config.year_min,
        config.year_max,
    )

    rng = random.Random(config.random_seed)
    client = make_client()
    chat = build_chat(client, config, print_llm_io=print_llm_io)

    logger.info("=== Stage 1/7: seed generation (n_seeds=%d) ===", config.n_seeds)
    seeds, seed_raw = generate_seeds(config, word_bank, rng, chat)
    write_jsonl(config.seeds_output, seeds)
    _write_intermediate(config.output_dir / SEED_RAW_NAME, seed_raw, label="seed_raw")
    if not seeds:
        write_json(
            config.output_dir / RUN_SUMMARY_NAME,
            {"status": "aborted", "reason": "no_seeds", "seed_raw": len(seed_raw)},
        )
        raise RuntimeError("no seeds generated")
    for seed in seeds:
        logger.info(
            "stage1 summary event=%s year=%s preview=%r",
            seed["event_id"],
            seed["year"],
            preview_text(seed["seed"]),
        )

    logger.info("=== Stage 2/7: fictsheet expansion ===")
    fictsheets, fictsheet_raw = generate_fictsheets(config, seeds, chat)
    write_jsonl(config.fictsheets_output, fictsheets)
    _write_intermediate(config.output_dir / FICTSHEET_RAW_NAME, fictsheet_raw, label="fictsheet_raw")
    for sheet in fictsheets:
        stats = text_stats(sheet["fictsheet"])
        logger.info(
            "stage2 summary event=%s chars=%d words=%d section_chars={entities:%d events:%d locations:%d times:%d reasons:%d}",
            sheet["event_id"],
            stats["chars"],
            stats["words"],
            len(sheet.get("entities") or ""),
            len(sheet.get("events") or ""),
            len(sheet.get("locations") or ""),
            len(sheet.get("times") or ""),
            len(sheet.get("reasons") or ""),
        )

    logger.info(
        "=== Stage 3/7: fiction writing (docs_per_style=%s) ===",
        config.documents_per_style,
    )
    fictions, fiction_raw = generate_fictions(config, seeds, fictsheets, rng, chat)
    write_jsonl(config.fictions_output, fictions)
    _write_intermediate(config.output_dir / FICTION_RAW_NAME, fiction_raw, label="fiction_raw")
    if not fictions:
        write_json(
            config.output_dir / RUN_SUMMARY_NAME,
            {
                "status": "aborted",
                "reason": "no_fictions",
                "seeds": len(seeds),
                "fictsheets": len(fictsheets),
            },
        )
        raise RuntimeError("no fictions generated")
    for fiction in fictions:
        stats = text_stats(fiction["fiction"])
        logger.info(
            "stage3 summary %s style=%s chars=%d words=%d keywords=%s preview=%r",
            fiction["fiction_id"],
            fiction["style"],
            stats["chars"],
            stats["words"],
            fiction.get("keywords"),
            preview_text(fiction["fiction"]),
        )

    logger.info(
        "=== Stage 4/7: fict QA generation + exact dedup (qa_per_fiction=%d) ===",
        config.qa_per_fiction,
    )
    fict_qa, fict_qa_raw = generate_fict_qa(config, seeds, fictsheets, fictions, chat)
    write_jsonl(config.fict_qa_output, fict_qa)
    _write_intermediate(config.output_dir / FICT_QA_RAW_NAME, fict_qa_raw, label="fict_qa_raw")
    root_count = sum(1 for row in fict_qa if row.get("duplicate_relationship") != "exact")
    dup_count = len(fict_qa) - root_count
    logger.info(
        "stage4 summary fict_qa raw=%d root=%d exact_dup=%d",
        len(fict_qa),
        root_count,
        dup_count,
    )

    logger.info("=== Stage 5/7: blind attempt + grade ===")
    blind_grades, blind_raw = grade_answers(config, fict_qa, fictions, mode="blind", chat=chat)
    write_jsonl(config.blind_grades_output, blind_grades)
    _write_intermediate(config.output_dir / BLIND_GRADE_RAW_NAME, blind_raw, label="blind_grade_raw")
    blind_correct = sum(1 for row in blind_grades if int(row.get("grade", 0)) == 1)
    logger.info(
        "stage5 summary graded=%d blind_correct=%d blind_incorrect=%d",
        len(blind_grades),
        blind_correct,
        len(blind_grades) - blind_correct,
    )

    logger.info("=== Stage 6/7: informed attempt + grade ===")
    informed_grades, informed_raw = grade_answers(
        config, fict_qa, fictions, mode="informed", chat=chat
    )
    write_jsonl(config.informed_grades_output, informed_grades)
    _write_intermediate(
        config.output_dir / INFORMED_GRADE_RAW_NAME, informed_raw, label="informed_grade_raw"
    )
    informed_correct = sum(1 for row in informed_grades if int(row.get("grade", 0)) == 1)
    logger.info(
        "stage6 summary graded=%d informed_correct=%d informed_incorrect=%d",
        len(informed_grades),
        informed_correct,
        len(informed_grades) - informed_correct,
    )

    logger.info("=== Stage 6b: filter blind-infeasible QA ===")
    filtered_qa, filter_decisions = filter_infeasible_qa(fict_qa, blind_grades)
    write_jsonl(config.filtered_qa_output, filtered_qa)
    _write_intermediate(
        config.output_dir / FILTER_DECISIONS_NAME, filter_decisions, label="filter_decisions"
    )
    kept = sum(1 for row in filter_decisions if row.get("kept"))
    logger.info(
        "stage6b summary decisions=%d kept_infeasible=%d dropped=%d",
        len(filter_decisions),
        kept,
        len(filter_decisions) - kept,
    )

    logger.info("=== Stage 7/7: MCQ distractor generation ===")
    mcq_rows, mcq_raw = generate_mcqs(config, seeds, fictsheets, fictions, filtered_qa, chat)
    write_jsonl(config.mcq_output, mcq_rows)
    _write_intermediate(config.output_dir / MCQ_RAW_NAME, mcq_raw, label="mcq_raw")

    completion_rows = build_completion_rows(filtered_qa)
    write_jsonl(config.completion_output, completion_rows)

    counts = {
        "seeds": len(seeds),
        "fictsheets": len(fictsheets),
        "fictions": len(fictions),
        "fict_qa": len(fict_qa),
        "fict_qa_roots": root_count,
        "fict_qa_exact_dups": dup_count,
        "blind_grades": len(blind_grades),
        "blind_correct": blind_correct,
        "informed_grades": len(informed_grades),
        "informed_correct": informed_correct,
        "filtered_qa": len(filtered_qa),
        "mcq": len(mcq_rows),
        "completion": len(completion_rows),
    }
    summary = {
        "status": "ok",
        "model": config.model,
        "print_llm_io": print_llm_io,
        "config": {
            "n_seeds": config.n_seeds,
            "documents_per_style": config.documents_per_style,
            "qa_per_fiction": config.qa_per_fiction,
            "random_seed": config.random_seed,
        },
        "counts": counts,
        "artifacts": {
            "primary": {
                "seeds": config.seeds_output.name,
                "fictsheets": config.fictsheets_output.name,
                "fictions": config.fictions_output.name,
                "fict_qa": config.fict_qa_output.name,
                "blind_grades": config.blind_grades_output.name,
                "informed_grades": config.informed_grades_output.name,
                "filtered_qa": config.filtered_qa_output.name,
                "mcq": config.mcq_output.name,
                "completion": config.completion_output.name,
            },
            "intermediates": {
                "inspiration_words_snapshot": INSPIRATION_SNAPSHOT_NAME,
                "seed_raw": SEED_RAW_NAME,
                "fictsheet_raw": FICTSHEET_RAW_NAME,
                "fiction_raw": FICTION_RAW_NAME,
                "fict_qa_raw": FICT_QA_RAW_NAME,
                "blind_grade_raw": BLIND_GRADE_RAW_NAME,
                "informed_grade_raw": INFORMED_GRADE_RAW_NAME,
                "filter_decisions": FILTER_DECISIONS_NAME,
                "mcq_raw": MCQ_RAW_NAME,
                "run_summary": RUN_SUMMARY_NAME,
            },
        },
    }
    summary_path = config.output_dir / RUN_SUMMARY_NAME
    write_json(summary_path, summary)
    logger.info("run complete counts=%s", json.dumps(counts))
    logger.info("run_summary=%s", summary_path)
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FictionalQA data curation / synthesis pipeline")
    parser.add_argument(
        "--config",
        type=Path,
        default=_PROJECT_DIR / "io_data/config/quick.yaml",
        help="Path to YAML config",
    )
    parser.add_argument(
        "--print-llm-io",
        action="store_true",
        help="Print full LLM prompts and responses to stdout and the run log (off by default)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config.resolve())
    config = bind_run_output_dir(config)
    log_path = setup_logging(config)
    logger.info("config=%s", args.config)
    logger.info("run_dir=%s", config.output_dir)
    logger.info("model=%s print_llm_io=%s", config.model, args.print_llm_io)
    try:
        counts = run_pipeline(config, print_llm_io=args.print_llm_io)
    except Exception:
        logger.exception("pipeline failed")
        logger.info("log file: %s", log_path)
        return 1
    logger.info(
        "outputs: filtered_qa=%s mcq=%s log=%s",
        config.filtered_qa_output,
        config.mcq_output,
        log_path,
    )
    logger.info("counts=%s", counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
