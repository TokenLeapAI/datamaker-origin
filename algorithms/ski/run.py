#!/usr/bin/env python3
"""Ski: synthetic knowledge ingestion data curation / synthesis (minimal quick run)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.config import SkiConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.format_modes import (  # noqa: E402
    build_pair_records,
    build_qc_asm_article,
    needs_qa_synthesis,
    needs_question_synthesis,
    zip_qa_contexts,
    zip_questions_contexts,
)
from lib.io_utils import (  # noqa: E402
    append_jsonl,
    fill_prompt_template,
    format_paragraphs_bullet_list,
    load_documents_jsonl,
    load_done_pair_keys,
    load_text_prompt,
)
from lib.ngram import get_ngram_windows  # noqa: E402
from lib.parse import parse_qa_pairs, parse_questions  # noqa: E402

logger = logging.getLogger(__name__)
_log_lock = threading.Lock()
_write_lock = threading.Lock()

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
FILE_LOG_LEVEL = "DEBUG"
SEED_PREVIEW_MAX_LEN = 60
DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_REASONING_EFFORTS = frozenset({"low", "medium", "high", "minimal", "none"})

MINIMUM_PAIR_KEYS = ("id", "doc_id", "mode", "ngram", "question", "index")
OPTIONAL_PAIR_KEYS = ("context", "answer")
EXTRA_PAIR_KEYS = ("model", "generated_at", "windows")
MINIMUM_ARTICLE_KEYS = ("id", "doc_id", "mode", "ngrams", "text", "pair_count")
EXTRA_ARTICLE_KEYS = ("model", "generated_at")


def setup_logging(config: SkiConfig) -> Path:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    file_log_path = config.run_log
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, LOG_LEVEL.upper()))
    console_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root.addHandler(console_handler)

    # mode="a": mode="w" truncates on Python 3.9 when httpx logs after logging.shutdown()
    file_handler = logging.FileHandler(file_log_path, mode="a", encoding="utf-8")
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


def preview_text(text: str, *, max_len: int = SEED_PREVIEW_MAX_LEN) -> str:
    stripped = text.strip()
    if len(stripped) <= max_len:
        return stripped
    return stripped[:max_len] + "..."


def log_llm_io(kind: str, prompt_name: str, text: str, *, enabled: bool) -> None:
    if not enabled:
        return
    stage = prompt_name.upper()
    logger.info("=== %s %s BEGIN ===\n%s\n=== %s %s END ===", stage, kind, text, stage, kind)


def log_item(index: int, total: int, message: str, *args: Any) -> None:
    with _log_lock:
        logger.info("[%d/%d] " + message, index, total, *args)


def project_record(
    record: dict[str, Any],
    keys: tuple[str, ...],
    optional: tuple[str, ...],
    extra: tuple[str, ...],
    *,
    include_extra: bool,
) -> dict[str, Any]:
    projected = {key: record[key] for key in keys if key in record}
    for key in optional:
        if key in record:
            projected[key] = record[key]
    if include_extra:
        for key in extra:
            if key in record:
                projected[key] = record[key]
    return projected


def chat(
    client: OpenAI,
    *,
    config: SkiConfig,
    prompt: str,
    prompt_name: str,
    print_llm_io: bool,
) -> str:
    log_llm_io("PROMPT", prompt_name, prompt, enabled=print_llm_io)
    kwargs: dict[str, Any] = {
        "model": config.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "top_p": config.top_p,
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
    log_llm_io("RESPONSE", prompt_name, text, enabled=print_llm_io)
    return text


def write_pair_records(
    *,
    config: SkiConfig,
    mode: str,
    records: list[dict[str, Any]],
    include_extra_fields: bool,
    done: set[str],
) -> int:
    path = config.mode_outputs[mode]
    written = 0
    with _write_lock:
        for record in records:
            record_id = str(record["id"])
            if record_id in done:
                continue
            projected = project_record(
                record,
                MINIMUM_PAIR_KEYS,
                OPTIONAL_PAIR_KEYS,
                EXTRA_PAIR_KEYS,
                include_extra=include_extra_fields,
            )
            append_jsonl(path, projected)
            done.add(record_id)
            written += 1
    return written


def write_article_record(
    *,
    config: SkiConfig,
    record: dict[str, Any],
    include_extra_fields: bool,
    done: set[str],
) -> int:
    path = config.mode_outputs["qc-asm"]
    record_id = str(record["id"])
    with _write_lock:
        if record_id in done:
            return 0
        projected = project_record(
            record,
            MINIMUM_ARTICLE_KEYS,
            (),
            EXTRA_ARTICLE_KEYS,
            include_extra=include_extra_fields,
        )
        append_jsonl(path, projected)
        done.add(record_id)
    return 1


def synthesize_doc_ngram(
    doc: dict[str, Any],
    ngram: int,
    *,
    index: int,
    total: int,
    config: SkiConfig,
    client: OpenAI,
    question_template: str,
    qa_template: str,
    print_llm_io: bool,
    want_questions: bool,
    want_qa: bool,
) -> dict[str, Any]:
    doc_id = doc["id"]
    windows = get_ngram_windows(doc["text"], ngram)
    result: dict[str, Any] = {
        "doc_id": doc_id,
        "ngram": ngram,
        "windows": windows,
        "questions": [],
        "qa_pairs": [],
        "ok_questions": False,
        "ok_qa": False,
        "error": None,
    }
    if not windows:
        result["error"] = "no_windows"
        log_item(index, total, "doc=%s n=%d no sentence windows", doc_id, ngram)
        return result

    paragraphs = format_paragraphs_bullet_list(windows)
    log_item(
        index,
        total,
        "doc=%s n=%d windows=%d preview=%r",
        doc_id,
        ngram,
        len(windows),
        preview_text(windows[0]),
    )

    if want_questions:
        prompt = fill_prompt_template(question_template, paragraphs=paragraphs)
        try:
            raw = chat(
                client,
                config=config,
                prompt=prompt,
                prompt_name="generate_questions",
                print_llm_io=print_llm_io,
            )
            questions = parse_questions(raw, expected=len(windows))
            result["questions"] = questions
            result["ok_questions"] = bool(questions)
            log_item(
                index,
                total,
                "doc=%s n=%d parsed %d question(s)",
                doc_id,
                ngram,
                len(questions),
            )
        except Exception as exc:  # noqa: BLE001
            result["error"] = f"question_llm:{exc}"
            log_item(index, total, "doc=%s n=%d question LLM error: %s", doc_id, ngram, exc)

    if want_qa:
        prompt = fill_prompt_template(qa_template, paragraphs=paragraphs)
        try:
            raw = chat(
                client,
                config=config,
                prompt=prompt,
                prompt_name="generate_qa",
                print_llm_io=print_llm_io,
            )
            pairs = parse_qa_pairs(raw, expected=len(windows))
            result["qa_pairs"] = pairs
            result["ok_qa"] = bool(pairs)
            log_item(
                index,
                total,
                "doc=%s n=%d parsed %d QA pair(s)",
                doc_id,
                ngram,
                len(pairs),
            )
        except Exception as exc:  # noqa: BLE001
            err = f"qa_llm:{exc}"
            result["error"] = err if result["error"] is None else f"{result['error']};{err}"
            log_item(index, total, "doc=%s n=%d QA LLM error: %s", doc_id, ngram, exc)

    return result


def emit_from_result(
    result: dict[str, Any],
    *,
    config: SkiConfig,
    include_extra_fields: bool,
    done_by_mode: dict[str, set[str]],
    qc_pairs_by_doc: dict[str, list[tuple[str, str]]],
) -> tuple[int, int]:
    """Write non-ASM pair modes for one (doc, ngram). Returns (written, failures)."""
    written = 0
    failures = 0
    now = datetime.now(timezone.utc).isoformat()
    doc_id = result["doc_id"]
    ngram = int(result["ngram"])
    windows: list[str] = result["windows"]

    modes = set(config.ski_modes)

    if result["ok_questions"]:
        questions: list[str] = result["questions"]
        if "qc-asm" in modes:
            qc_pairs_by_doc.setdefault(doc_id, []).extend(
                zip_questions_contexts(questions, windows)
            )
        for mode in ("q", "qc"):
            if mode not in modes:
                continue
            records = build_pair_records(
                doc_id=doc_id,
                mode=mode,
                ngram=ngram,
                questions=questions,
                windows=windows,
                model=config.model,
                generated_at=now,
            )
            if not records:
                failures += 1
                continue
            written += write_pair_records(
                config=config,
                mode=mode,
                records=records,
                include_extra_fields=include_extra_fields,
                done=done_by_mode[mode],
            )
    elif needs_question_synthesis(modes):
        failures += 1

    if result["ok_qa"]:
        pairs = result["qa_pairs"]
        questions = [p["q"] for p in pairs]
        answers = [p["a"] for p in pairs]
        # Align windows for context-bearing modes.
        aligned = zip_qa_contexts(pairs, windows)
        aligned_questions = [q for q, _, _ in aligned]
        aligned_windows = [c for _, c, _ in aligned]
        aligned_answers = [a for _, _, a in aligned]
        for mode in ("qa", "qca", "qa-asm", "qca-asm"):
            if mode not in modes:
                continue
            use_q = aligned_questions if mode in {"qca", "qca-asm"} else questions
            use_c = aligned_windows if mode in {"qca", "qca-asm"} else windows
            use_a = aligned_answers if mode in {"qca", "qca-asm"} else answers
            if mode in {"qa", "qa-asm"}:
                use_q = questions[: min(len(questions), len(windows))]
                use_c = windows[: len(use_q)]
                use_a = answers[: len(use_q)]
            records = build_pair_records(
                doc_id=doc_id,
                mode=mode,
                ngram=ngram,
                questions=use_q,
                windows=use_c,
                answers=use_a,
                model=config.model,
                generated_at=now,
            )
            if not records:
                failures += 1
                continue
            written += write_pair_records(
                config=config,
                mode=mode,
                records=records,
                include_extra_fields=include_extra_fields,
                done=done_by_mode[mode],
            )
    elif needs_qa_synthesis(modes):
        failures += 1

    return written, failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ski synthetic knowledge ingestion (data curation / synthesis only)"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_PROJECT_DIR / "io_data/config/quick.yaml",
        help="Path to YAML config",
    )
    parser.add_argument(
        "--include-extra-fields",
        action="store_true",
        help="Include model / generated_at / windows provenance fields",
    )
    parser.add_argument(
        "--print-llm-io",
        action="store_true",
        help="Print full LLM prompts and responses to stdout and the run log",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = load_config(args.config.resolve())
        config = bind_run_output_dir(config)
    except Exception as exc:  # noqa: BLE001
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    setup_logging(config)
    logger.info("run_dir=%s", config.output_dir)
    logger.info("modes=%s ngrams=%s model=%s", list(config.ski_modes), list(config.ngrams), config.model)

    try:
        documents = load_documents_jsonl(config.documents)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load documents: %s", exc)
        return 1

    logger.info("loaded %d document(s) from %s", len(documents), config.documents)

    want_questions = needs_question_synthesis(config.ski_modes)
    want_qa = needs_qa_synthesis(config.ski_modes)
    question_template = (
        load_text_prompt(config.prompt_generate_questions_path) if want_questions else ""
    )
    qa_template = load_text_prompt(config.prompt_generate_qa_path) if want_qa else ""

    done_by_mode: dict[str, set[str]] = {}
    for mode in config.ski_modes:
        path = config.mode_outputs[mode]
        done_by_mode[mode] = load_done_pair_keys(path) if path.exists() else set()
        if done_by_mode[mode]:
            logger.info("resume mode=%s existing=%d", mode, len(done_by_mode[mode]))

    jobs: list[tuple[dict[str, Any], int]] = [
        (doc, ngram) for doc in documents for ngram in config.ngrams
    ]
    total = len(jobs)
    client = make_client()
    qc_pairs_by_doc: dict[str, list[tuple[str, str]]] = {doc["id"]: [] for doc in documents}

    successes = 0
    failures = 0
    written_total = 0

    def _run_one(job_index: int, doc: dict[str, Any], ngram: int) -> dict[str, Any]:
        return synthesize_doc_ngram(
            doc,
            ngram,
            index=job_index,
            total=total,
            config=config,
            client=client,
            question_template=question_template,
            qa_template=qa_template,
            print_llm_io=args.print_llm_io,
            want_questions=want_questions,
            want_qa=want_qa,
        )

    results: list[dict[str, Any]] = []
    if config.workers == 1:
        for job_index, (doc, ngram) in enumerate(jobs, start=1):
            results.append(_run_one(job_index, doc, ngram))
    else:
        with ThreadPoolExecutor(max_workers=config.workers) as pool:
            futures = {
                pool.submit(_run_one, job_index, doc, ngram): (doc, ngram)
                for job_index, (doc, ngram) in enumerate(jobs, start=1)
            }
            for future in as_completed(futures):
                results.append(future.result())

    for result in results:
        wrote, failed = emit_from_result(
            result,
            config=config,
            include_extra_fields=args.include_extra_fields,
            done_by_mode=done_by_mode,
            qc_pairs_by_doc=qc_pairs_by_doc,
        )
        written_total += wrote
        failures += failed
        if result["ok_questions"] or result["ok_qa"]:
            successes += 1
        elif result["error"] is not None or not result["windows"]:
            failures += 1

    if "qc-asm" in config.ski_modes:
        now = datetime.now(timezone.utc).isoformat()
        for doc in documents:
            doc_id = doc["id"]
            article = build_qc_asm_article(
                doc_id=doc_id,
                ngrams=list(config.ngrams),
                question_context_pairs=qc_pairs_by_doc.get(doc_id, []),
                model=config.model,
                generated_at=now,
            )
            if article is None:
                logger.warning("qc-asm empty for doc=%s", doc_id)
                failures += 1
                continue
            written_total += write_article_record(
                config=config,
                record=article,
                include_extra_fields=args.include_extra_fields,
                done=done_by_mode["qc-asm"],
            )

    logger.info(
        "done successes=%d failures=%d records_written=%d run_dir=%s",
        successes,
        failures,
        written_total,
        config.output_dir,
    )
    for mode in config.ski_modes:
        path = config.mode_outputs[mode]
        count = len(load_done_pair_keys(path)) if path.exists() else 0
        logger.info("output mode=%s path=%s records=%d", mode, path.name, count)

    if successes == 0 and total > 0:
        return 1
    if failures > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
