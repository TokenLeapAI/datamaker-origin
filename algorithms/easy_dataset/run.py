#!/usr/bin/env python3
"""Easy Dataset: document → hybrid chunk → (persona) QA synthesis (minimal quick run)."""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI

from lib.chunking import build_chunk_records
from lib.config import EasyDatasetConfig, bind_run_output_dir, load_config
from lib.export import (
    EXTRA_QA_KEYS,
    MINIMUM_QA_KEYS,
    OPTIONAL_QA_KEYS,
    build_qa_record,
    project_record,
    to_alpaca,
    to_sharegpt,
)
from lib.io_utils import (
    append_jsonl,
    fill_prompt_template,
    load_documents_jsonl,
    load_done_ids,
    load_text_prompt,
)
from lib.parse import (
    apply_question_mark_dropout,
    format_ga_instruction,
    format_ga_pair_label,
    parse_answer,
    parse_cot,
    parse_ga_pairs,
    parse_questions,
)

_PROJECT_DIR = Path(__file__).resolve().parent


@dataclass
class ChatResult:
    content: str
    reasoning: str | None = None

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


def setup_logging(config: EasyDatasetConfig) -> Path:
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


def _extract_reasoning(message: Any) -> str | None:
    reasoning = getattr(message, "reasoning", None)
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip()
    if isinstance(reasoning, dict):
        for key in ("content", "text"):
            value = reasoning.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    model_extra = getattr(message, "model_extra", None) or {}
    if isinstance(model_extra, dict):
        for key in ("reasoning", "reasoning_content"):
            value = model_extra.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def chat(
    client: OpenAI,
    *,
    config: EasyDatasetConfig,
    prompt: str,
    prompt_name: str,
    print_llm_io: bool,
    model: str | None = None,
) -> ChatResult:
    log_llm_io("PROMPT", prompt_name, prompt, enabled=print_llm_io)
    kwargs: dict[str, Any] = {
        "model": model or config.model,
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
    reasoning: str | None = None
    if response.choices:
        message = response.choices[0].message
        text = (message.content if message is not None else None) or ""
        if message is not None:
            reasoning = _extract_reasoning(message)
    log_llm_io("RESPONSE", prompt_name, text, enabled=print_llm_io)
    if reasoning:
        log_llm_io("REASONING", prompt_name, reasoning, enabled=print_llm_io)
        return ChatResult(content=text, reasoning=reasoning)
    return ChatResult(content=text, reasoning=None)


def write_record(path: Path, record: dict[str, Any], done: set[str]) -> int:
    record_id = str(record["id"])
    with _write_lock:
        if record_id in done:
            return 0
        append_jsonl(path, record)
        done.add(record_id)
    return 1


def synthesize_ga_pairs(
    doc: dict[str, Any],
    *,
    config: EasyDatasetConfig,
    client: OpenAI,
    template: str,
    print_llm_io: bool,
) -> list[dict[str, Any]]:
    prompt = fill_prompt_template(
        template,
        text=doc["text"],
        n_pairs=str(config.ga_pairs_per_doc),
    )
    raw = chat(
        client,
        config=config,
        prompt=prompt,
        prompt_name="ga_generation",
        print_llm_io=print_llm_io,
    )
    pairs = parse_ga_pairs(raw.content, expected=config.ga_pairs_per_doc)
    records: list[dict[str, Any]] = []
    for index, pair in enumerate(pairs):
        records.append(
            {
                "id": f"{doc['id']}__ga_{index}",
                "doc_id": doc["id"],
                "index": index,
                **pair,
            }
        )
    return records


def generate_questions_for_chunk(
    chunk: dict[str, Any],
    *,
    config: EasyDatasetConfig,
    client: OpenAI,
    template: str,
    print_llm_io: bool,
    rng: random.Random,
    ga_pair: dict[str, Any] | None = None,
) -> list[str]:
    if ga_pair is None:
        ga_instruction = "(none)"
        ga_prompt_note = ""
        ga_prompt_check = ""
    else:
        genre, audience = format_ga_pair_label(ga_pair)
        ga_instruction = format_ga_instruction(genre, audience)
        ga_prompt_note = ", and incorporate the specified genre-audience perspective"
        ga_prompt_check = "- Question style matches the specified genre and audience"

    prompt = fill_prompt_template(
        template,
        text=chunk["content"],
        text_length=str(len(chunk["content"])),
        number=str(config.questions_per_chunk),
        ga_instruction=ga_instruction,
        ga_prompt_note=ga_prompt_note,
        ga_prompt_check=ga_prompt_check,
    )
    raw = chat(
        client,
        config=config,
        prompt=prompt,
        prompt_name="generate_questions",
        print_llm_io=print_llm_io,
    )
    questions = parse_questions(raw.content, expected=config.questions_per_chunk)
    return apply_question_mark_dropout(
        questions,
        config.question_mark_dropout_prob,
        rng,
    )


def generate_answer_for_question(
    chunk: dict[str, Any],
    question: str,
    *,
    config: EasyDatasetConfig,
    client: OpenAI,
    naive_template: str,
    persona_template: str,
    print_llm_io: bool,
    ga_pair: dict[str, Any] | None = None,
) -> tuple[str, str | None]:
    """Return (answer, native_model_reasoning_or_none)."""
    if ga_pair is None:
        prompt = fill_prompt_template(
            naive_template,
            text=chunk["content"],
            question=question,
        )
        prompt_name = "generate_answer"
    else:
        genre, audience = format_ga_pair_label(ga_pair)
        prompt = fill_prompt_template(
            persona_template,
            text=chunk["content"],
            question=question,
            genre=genre,
            audience=audience,
        )
        prompt_name = "generate_answer_persona"
    raw = chat(
        client,
        config=config,
        prompt=prompt,
        prompt_name=prompt_name,
        print_llm_io=print_llm_io,
    )
    return parse_answer(raw.content), raw.reasoning


def synthesize_cot_for_qa(
    chunk: dict[str, Any],
    question: str,
    answer: str,
    *,
    config: EasyDatasetConfig,
    client: OpenAI,
    template: str,
    print_llm_io: bool,
) -> str:
    prompt = fill_prompt_template(
        template,
        text=chunk["content"],
        question=question,
        answer=answer,
    )
    raw = chat(
        client,
        config=config,
        prompt=prompt,
        prompt_name="synthesize_cot",
        print_llm_io=print_llm_io,
    )
    return parse_cot(raw.content)


def optimize_cot_for_qa(
    question: str,
    answer: str,
    cot: str,
    *,
    config: EasyDatasetConfig,
    client: OpenAI,
    template: str,
    print_llm_io: bool,
) -> str:
    prompt = fill_prompt_template(
        template,
        question=question,
        answer=answer,
        cot=cot,
    )
    raw = chat(
        client,
        config=config,
        prompt=prompt,
        prompt_name="optimize_cot",
        print_llm_io=print_llm_io,
    )
    return parse_cot(raw.content)


def resolve_cot(
    chunk: dict[str, Any],
    question: str,
    answer: str,
    *,
    native_reasoning: str | None,
    config: EasyDatasetConfig,
    client: OpenAI,
    synthesize_template: str | None,
    optimize_template: str | None,
    print_llm_io: bool,
) -> tuple[str | None, str | None]:
    """Return (cot, cot_source) using model reasoning → synthesize → optimize."""
    cot: str | None = None
    source: str | None = None

    if native_reasoning and native_reasoning.strip():
        cot = native_reasoning.strip()
        source = "model"
    elif config.cot_synthesis:
        if synthesize_template is None:
            raise ValueError("synthesize_cot template required when cot_synthesis=true")
        cot = synthesize_cot_for_qa(
            chunk,
            question,
            answer,
            config=config,
            client=client,
            template=synthesize_template,
            print_llm_io=print_llm_io,
        )
        source = "synthesized"

    if cot is None:
        return None, None

    if config.cot_optimize:
        if optimize_template is None:
            raise ValueError("optimize_cot template required when cot_optimize=true")
        cot = optimize_cot_for_qa(
            question,
            answer,
            cot,
            config=config,
            client=client,
            template=optimize_template,
            print_llm_io=print_llm_io,
        )
        source = "optimized"

    return cot, source


def process_question_job(
    job: dict[str, Any],
    *,
    index: int,
    total: int,
    config: EasyDatasetConfig,
    client: OpenAI,
    question_template: str,
    answer_template: str,
    answer_persona_template: str,
    synthesize_cot_template: str | None,
    optimize_cot_template: str | None,
    print_llm_io: bool,
    include_extra_fields: bool,
    done_qa: set[str],
    rng: random.Random,
) -> tuple[int, int, list[dict[str, Any]]]:
    """Returns (written, failures, qa_records)."""
    chunk = job["chunk"]
    ga_pair = job.get("ga_pair")
    doc_id = chunk["doc_id"]
    chunk_id = chunk["id"]
    label = chunk_id if ga_pair is None else f"{chunk_id}|{ga_pair['id']}"
    log_item(
        index,
        total,
        "job=%s preview=%r",
        label,
        preview_text(chunk["content"]),
    )

    written = 0
    failures = 0
    qa_records: list[dict[str, Any]] = []
    now = datetime.now(timezone.utc).isoformat()

    try:
        questions = generate_questions_for_chunk(
            chunk,
            config=config,
            client=client,
            template=question_template,
            print_llm_io=print_llm_io,
            rng=rng,
            ga_pair=ga_pair,
        )
    except Exception as exc:  # noqa: BLE001
        log_item(index, total, "job=%s question error: %s", label, exc)
        return 0, 1, []

    log_item(index, total, "job=%s questions=%d", label, len(questions))

    for q_index, question in enumerate(questions):
        record_id = (
            f"{chunk_id}__q{q_index}"
            if ga_pair is None
            else f"{chunk_id}__{ga_pair['id']}__q{q_index}"
        )
        if record_id in done_qa:
            log_item(index, total, "job=%s skip existing id=%s", label, record_id)
            continue
        try:
            answer, native_reasoning = generate_answer_for_question(
                chunk,
                question,
                config=config,
                client=client,
                naive_template=answer_template,
                persona_template=answer_persona_template,
                print_llm_io=print_llm_io,
                ga_pair=ga_pair,
            )
        except Exception as exc:  # noqa: BLE001
            log_item(index, total, "job=%s answer error q=%d: %s", label, q_index, exc)
            failures += 1
            continue

        cot: str | None = None
        cot_source: str | None = None
        if config.cot_synthesis or config.cot_optimize or native_reasoning:
            try:
                cot, cot_source = resolve_cot(
                    chunk,
                    question,
                    answer,
                    native_reasoning=native_reasoning,
                    config=config,
                    client=client,
                    synthesize_template=synthesize_cot_template,
                    optimize_template=optimize_cot_template,
                    print_llm_io=print_llm_io,
                )
            except Exception as exc:  # noqa: BLE001
                log_item(index, total, "job=%s cot error q=%d: %s", label, q_index, exc)
                failures += 1
                continue
            if cot is not None:
                log_item(
                    index,
                    total,
                    "job=%s cot_source=%s q=%d",
                    label,
                    cot_source,
                    q_index,
                )

        record = build_qa_record(
            record_id=record_id,
            doc_id=doc_id,
            chunk_id=chunk_id,
            question=question,
            answer=answer,
            synthesis_mode=config.synthesis_mode,
            question_index=q_index,
            model=config.model,
            generated_at=now,
            chunk_content=chunk["content"],
            ga_pair_id=None if ga_pair is None else ga_pair["id"],
            genre_title=None if ga_pair is None else ga_pair["genre_title"],
            audience_title=None if ga_pair is None else ga_pair["audience_title"],
            cot=cot,
            cot_source=cot_source,
        )
        projected = project_record(
            record,
            MINIMUM_QA_KEYS,
            OPTIONAL_QA_KEYS,
            EXTRA_QA_KEYS,
            include_extra=include_extra_fields,
        )
        wrote = write_record(config.output_files["qa"], projected, done_qa)
        written += wrote
        if wrote:
            qa_records.append(record)
            log_item(index, total, "job=%s wrote id=%s", label, record_id)

    if not questions:
        failures += 1
    return written, failures, qa_records


def export_formats(
    qa_records: list[dict[str, Any]],
    *,
    config: EasyDatasetConfig,
) -> None:
    if "alpaca" in config.export_formats:
        path = config.output_files["alpaca"]
        for record in qa_records:
            append_jsonl(path, to_alpaca(record))
    if "sharegpt" in config.export_formats:
        path = config.output_files["sharegpt"]
        for record in qa_records:
            append_jsonl(path, to_sharegpt(record))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Easy Dataset data curation / synthesis (minimal quick run)"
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
        help="Include model / generated_at / chunk_content provenance fields",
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
    seed = config.random_seed if config.random_seed is not None else random.randrange(2**31)
    rng = random.Random(seed)
    logger.info("run_dir=%s", config.output_dir)
    logger.info(
        "mode=%s model=%s seed=%d exports=%s",
        config.synthesis_mode,
        config.model,
        seed,
        list(config.export_formats),
    )

    try:
        documents = load_documents_jsonl(config.documents)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load documents: %s", exc)
        return 1
    logger.info("loaded %d document(s) from %s", len(documents), config.documents)

    # Stage 2: hybrid chunking
    all_chunks: list[dict[str, Any]] = []
    for doc in documents:
        chunks = build_chunk_records(
            doc["id"],
            doc["text"],
            min_length=config.chunk_min_length,
            max_length=config.chunk_max_length,
            delimiters=config.chunk_delimiters,
            max_chunks=config.max_chunks,
        )
        logger.info(
            "doc=%s chunks=%d preview=%r",
            doc["id"],
            len(chunks),
            preview_text(chunks[0]["content"]) if chunks else "",
        )
        if not chunks:
            logger.warning("doc=%s produced no chunks", doc["id"])
            continue
        for chunk in chunks:
            append_jsonl(config.output_files["chunks"], chunk)
            all_chunks.append(chunk)

    if not all_chunks:
        logger.error("No chunks produced; aborting")
        return 1

    # Stage 3: persona GA pairs (optional)
    ga_by_doc: dict[str, list[dict[str, Any]]] = {doc["id"]: [] for doc in documents}
    client = make_client()
    if config.synthesis_mode == "persona":
        ga_template = load_text_prompt(config.prompt_ga_generation_path)
        for doc in documents:
            try:
                pairs = synthesize_ga_pairs(
                    doc,
                    config=config,
                    client=client,
                    template=ga_template,
                    print_llm_io=args.print_llm_io,
                )
            except Exception as exc:  # noqa: BLE001
                logger.error("doc=%s GA generation failed: %s", doc["id"], exc)
                return 1
            ga_by_doc[doc["id"]] = pairs
            for pair in pairs:
                append_jsonl(config.output_files["ga_pairs"], pair)
            logger.info("doc=%s ga_pairs=%d", doc["id"], len(pairs))

    question_template = load_text_prompt(config.prompt_generate_questions_path)
    answer_template = load_text_prompt(config.prompt_generate_answer_path)
    answer_persona_template = load_text_prompt(
        config.prompt_generate_answer_persona_path
    )
    synthesize_cot_template = (
        load_text_prompt(config.prompt_synthesize_cot_path)
        if config.cot_synthesis
        else None
    )
    optimize_cot_template = (
        load_text_prompt(config.prompt_optimize_cot_path)
        if config.cot_optimize
        else None
    )
    logger.info(
        "cot_synthesis=%s cot_optimize=%s",
        config.cot_synthesis,
        config.cot_optimize,
    )

    jobs: list[dict[str, Any]] = []
    for chunk in all_chunks:
        if config.synthesis_mode == "naive":
            jobs.append({"chunk": chunk, "ga_pair": None})
        else:
            pairs = ga_by_doc.get(chunk["doc_id"], [])
            if not pairs:
                logger.error("No GA pairs for doc=%s", chunk["doc_id"])
                return 1
            for ga_pair in pairs:
                jobs.append({"chunk": chunk, "ga_pair": ga_pair})

    done_qa = (
        load_done_ids(config.output_files["qa"])
        if config.output_files["qa"].exists()
        else set()
    )
    if done_qa:
        logger.info("resume existing qa records=%d", len(done_qa))

    total = len(jobs)
    written_total = 0
    failures = 0
    all_qa: list[dict[str, Any]] = []

    def _run_one(job_index: int, job: dict[str, Any]) -> tuple[int, int, list[dict[str, Any]]]:
        # Per-job RNG derived from global seed for reproducibility under workers>1.
        job_rng = random.Random(seed + job_index * 1009)
        return process_question_job(
            job,
            index=job_index,
            total=total,
            config=config,
            client=client,
            question_template=question_template,
            answer_template=answer_template,
            answer_persona_template=answer_persona_template,
            synthesize_cot_template=synthesize_cot_template,
            optimize_cot_template=optimize_cot_template,
            print_llm_io=args.print_llm_io,
            include_extra_fields=args.include_extra_fields,
            done_qa=done_qa,
            rng=job_rng,
        )

    if config.workers == 1:
        for job_index, job in enumerate(jobs, start=1):
            wrote, failed, records = _run_one(job_index, job)
            written_total += wrote
            failures += failed
            all_qa.extend(records)
    else:
        with ThreadPoolExecutor(max_workers=config.workers) as pool:
            futures = {
                pool.submit(_run_one, job_index, job): job
                for job_index, job in enumerate(jobs, start=1)
            }
            for future in as_completed(futures):
                wrote, failed, records = future.result()
                written_total += wrote
                failures += failed
                all_qa.extend(records)

    export_formats(all_qa, config=config)

    logger.info(
        "done qa_written=%d failures=%d jobs=%d run_dir=%s",
        written_total,
        failures,
        total,
        config.output_dir,
    )
    logger.info("chunks=%s", config.output_files["chunks"].name)
    if config.synthesis_mode == "persona":
        logger.info("ga_pairs=%s", config.output_files["ga_pairs"].name)
    for fmt in config.export_formats:
        path = config.output_files[fmt]
        count = len(load_done_ids(path)) if fmt == "qa" and path.exists() else (
            sum(1 for _ in path.open(encoding="utf-8")) if path.exists() else 0
        )
        logger.info("output format=%s path=%s records=%d", fmt, path.name, count)

    if written_total == 0 and total > 0 and not done_qa:
        return 1
    if failures > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
