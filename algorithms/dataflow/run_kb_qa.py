#!/usr/bin/env python3
"""DataFlow UC1: domain knowledge → cleaned chunks → multi-hop QA (minimal quick run)."""

from __future__ import annotations

import argparse
import logging
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.chunking import build_chunk_records, sliding_sentence_windows  # noqa: E402
from lib.config import bind_kb_qa_run_dir, load_kb_qa_config  # noqa: E402
from lib.io_utils import (  # noqa: E402
    append_jsonl,
    fill_prompt_template,
    load_documents_jsonl,
    load_done_ids,
    load_text_prompt,
    project_record,
)
from lib.llm_utils import chat, make_client, preview_text  # noqa: E402
from lib.logging_utils import setup_logging  # noqa: E402
from lib.parse import parse_cleaned_text, parse_multihop_qa  # noqa: E402

logger = logging.getLogger(__name__)
_log_lock = threading.Lock()
_write_lock = threading.Lock()

MINIMUM_QA_KEYS = (
    "id",
    "chunk_id",
    "doc_id",
    "question",
    "answer",
    "reasoning_steps",
    "supporting_facts",
    "type",
)
EXTRA_QA_KEYS = ("model", "generated_at", "window_index", "window_text")
MINIMUM_ALPACA_KEYS = ("instruction", "input", "output")
EXTRA_ALPACA_KEYS = ("id", "model", "generated_at")


def log_item(index: int, total: int, message: str, *args: Any) -> None:
    with _log_lock:
        logger.info("[%d/%d] " + message, index, total, *args)


def write_record(path: Path, record: dict[str, Any], done: set[str]) -> int:
    record_id = str(record["id"])
    with _write_lock:
        if record_id in done:
            return 0
        append_jsonl(path, record)
        done.add(record_id)
    return 1


def process_chunk(
    chunk: dict[str, Any],
    *,
    index: int,
    total: int,
    config: Any,
    client: Any,
    cleaner_template: str,
    qa_template: str,
    system_template: str,
    print_llm_io: bool,
    include_extra_fields: bool,
    done_cleaned: set[str],
    done_qa: set[str],
) -> tuple[int, int]:
    written = 0
    failures = 0
    now = datetime.now(timezone.utc).isoformat()
    log_item(index, total, "chunk=%s preview=%r", chunk["id"], preview_text(chunk["content"]))

    cleaned_id = f"{chunk['id']}__cleaned"
    cleaned_text = chunk["content"]
    if cleaned_id not in done_cleaned:
        try:
            prompt = fill_prompt_template(cleaner_template, raw_content=chunk["content"])
            raw = chat(
                client,
                model=config.model,
                temperature=config.temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                prompt=prompt,
                prompt_name="knowledge_cleaner",
                print_llm_io=print_llm_io,
            )
            cleaned_text = parse_cleaned_text(raw.content)
            record = {
                "id": cleaned_id,
                "doc_id": chunk["doc_id"],
                "chunk_id": chunk["id"],
                "cleaned_text": cleaned_text,
            }
            if include_extra_fields:
                record["model"] = config.model
                record["generated_at"] = now
            wrote = write_record(config.output_files["cleaned"], record, done_cleaned)
            written += wrote
        except Exception as exc:  # noqa: BLE001
            log_item(index, total, "chunk=%s clean error: %s", chunk["id"], exc)
            failures += 1
            return written, failures
    else:
        log_item(index, total, "chunk=%s skip existing cleaned", chunk["id"])

    windows = sliding_sentence_windows(cleaned_text, window_size=3)
    qa_count = 0
    for w_index, window in enumerate(windows):
        if qa_count >= config.num_q:
            break
        qa_id = f"{chunk['id']}__q{qa_count}"
        if qa_id in done_qa:
            log_item(index, total, "chunk=%s skip existing qa=%s", chunk["id"], qa_id)
            qa_count += 1
            continue
        try:
            prompt = fill_prompt_template(qa_template, text=window)
            raw = chat(
                client,
                model=config.model,
                temperature=config.temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                prompt=prompt,
                prompt_name="multihop_qa",
                print_llm_io=print_llm_io,
                system=system_template,
            )
            parsed = parse_multihop_qa(raw.content)
        except Exception as exc:  # noqa: BLE001
            log_item(index, total, "chunk=%s qa error w=%d: %s", chunk["id"], w_index, exc)
            failures += 1
            continue

        qa_record = {
            "id": qa_id,
            "chunk_id": chunk["id"],
            "doc_id": chunk["doc_id"],
            "question": parsed["question"],
            "answer": parsed["answer"],
            "reasoning_steps": parsed["reasoning_steps"],
            "supporting_facts": parsed["supporting_facts"],
            "type": parsed["type"],
            "window_index": w_index,
            "window_text": window,
            "model": config.model,
            "generated_at": now,
        }
        projected = project_record(
            qa_record, MINIMUM_QA_KEYS, EXTRA_QA_KEYS, include_extra=include_extra_fields
        )
        wrote = write_record(config.output_files["qa"], projected, done_qa)
        written += wrote

        alpaca = {
            "instruction": "Answer the question based on the provided knowledge.",
            "input": parsed["question"],
            "output": parsed["answer"],
            "id": qa_id,
            "model": config.model,
            "generated_at": now,
        }
        append_jsonl(
            config.output_files["alpaca"],
            project_record(
                alpaca,
                MINIMUM_ALPACA_KEYS,
                EXTRA_ALPACA_KEYS,
                include_extra=include_extra_fields,
            ),
        )
        qa_count += 1
        log_item(index, total, "chunk=%s wrote qa=%s", chunk["id"], qa_id)

    if qa_count == 0:
        failures += 1
    return written, failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DataFlow KB-QA pipeline (minimal quick run)"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_PROJECT_DIR / "io_data/config/kb_qa_quick.yaml",
    )
    parser.add_argument("--include-extra-fields", action="store_true")
    parser.add_argument("--print-llm-io", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = bind_kb_qa_run_dir(load_kb_qa_config(args.config.resolve()))
    except Exception as exc:  # noqa: BLE001
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    setup_logging(config.run_log)
    seed = config.random_seed if config.random_seed is not None else random.randrange(2**31)
    random.seed(seed)
    logger.info("run_dir=%s model=%s seed=%d", config.output_dir, config.model, seed)

    try:
        documents = load_documents_jsonl(config.documents)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load documents: %s", exc)
        return 1
    logger.info("loaded %d document(s)", len(documents))

    all_chunks: list[dict[str, Any]] = []
    for doc in documents:
        chunks = build_chunk_records(
            doc["id"],
            doc["text"],
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            max_chunks=config.max_chunks,
        )
        for chunk in chunks:
            append_jsonl(config.output_files["chunks"], chunk)
            all_chunks.append(chunk)
        logger.info("doc=%s chunks=%d", doc["id"], len(chunks))

    if not all_chunks:
        logger.error("No chunks produced; aborting")
        return 1

    cleaner_template = load_text_prompt(config.prompt_knowledge_cleaner_path)
    qa_template = load_text_prompt(config.prompt_multihop_qa_path)
    system_template = load_text_prompt(config.prompt_multihop_qa_system_path)
    client = make_client()

    done_cleaned = (
        load_done_ids(config.output_files["cleaned"])
        if config.output_files["cleaned"].exists()
        else set()
    )
    done_qa = (
        load_done_ids(config.output_files["qa"])
        if config.output_files["qa"].exists()
        else set()
    )
    if done_qa:
        logger.info("resume existing qa records=%d", len(done_qa))

    total = len(all_chunks)
    written_total = 0
    failures = 0

    def _run_one(job_index: int, chunk: dict[str, Any]) -> tuple[int, int]:
        return process_chunk(
            chunk,
            index=job_index,
            total=total,
            config=config,
            client=client,
            cleaner_template=cleaner_template,
            qa_template=qa_template,
            system_template=system_template,
            print_llm_io=args.print_llm_io,
            include_extra_fields=args.include_extra_fields,
            done_cleaned=done_cleaned,
            done_qa=done_qa,
        )

    if config.workers == 1:
        for job_index, chunk in enumerate(all_chunks, start=1):
            wrote, failed = _run_one(job_index, chunk)
            written_total += wrote
            failures += failed
    else:
        with ThreadPoolExecutor(max_workers=config.workers) as pool:
            futures = {
                pool.submit(_run_one, job_index, chunk): chunk
                for job_index, chunk in enumerate(all_chunks, start=1)
            }
            for future in as_completed(futures):
                wrote, failed = future.result()
                written_total += wrote
                failures += failed

    logger.info(
        "done written=%d failures=%d chunks=%d run_dir=%s",
        written_total,
        failures,
        total,
        config.output_dir,
    )
    if written_total == 0 and total > 0 and not done_qa:
        return 1
    if failures > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
