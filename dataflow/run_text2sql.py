#!/usr/bin/env python3
"""DataFlow UC4: Text2SQL prompt + CoT refine without live DB (minimal quick run)."""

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

from lib.config import bind_text2sql_run_dir, load_text2sql_config  # noqa: E402
from lib.io_utils import (  # noqa: E402
    append_jsonl,
    fill_prompt_template,
    load_done_ids,
    load_text2sql_jsonl,
    load_text_prompt,
    project_record,
)
from lib.llm_utils import chat, make_client, preview_text  # noqa: E402
from lib.logging_utils import setup_logging  # noqa: E402
from lib.parse import heuristic_sql_difficulty  # noqa: E402

logger = logging.getLogger(__name__)
_log_lock = threading.Lock()
_write_lock = threading.Lock()

MINIMUM_KEYS = (
    "id",
    "db_id",
    "schema",
    "question",
    "SQL",
    "prompt",
    "cot_reasoning",
    "difficulty",
)
EXTRA_KEYS = ("evidence", "model", "generated_at")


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


def process_item(
    item: dict[str, Any],
    *,
    index: int,
    total: int,
    config: Any,
    client: Any,
    templates: dict[str, str],
    print_llm_io: bool,
    include_extra_fields: bool,
    done: set[str],
) -> tuple[int, int]:
    record_id = item["id"]
    if record_id in done:
        log_item(index, total, "skip existing id=%s", record_id)
        return 0, 0

    log_item(index, total, "id=%s preview=%r", record_id, preview_text(item["question"]))
    now = datetime.now(timezone.utc).isoformat()
    evidence = item.get("evidence", "")
    question_and_evidence = (
        f"{evidence}\n{item['question']}" if evidence else item["question"]
    )

    # Upstream Text2SQLPromptGenerator fills the training prompt locally (no LLM).
    training_prompt = fill_prompt_template(
        templates["prompt"],
        db_engine=config.db_engine,
        db_details=item["schema"],
        question_and_evidence=question_and_evidence,
    ).strip()
    if not training_prompt:
        log_item(index, total, "id=%s error: empty training prompt template", record_id)
        return 0, 1

    try:
        cot_fill = fill_prompt_template(
            templates["cot"],
            schema_str=item["schema"],
            question_with_evidence=question_and_evidence,
            sql=item["SQL"],
        )
        cot_raw = chat(
            client,
            model=config.model,
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            prompt=cot_fill,
            prompt_name="text2sql_cot",
            print_llm_io=print_llm_io,
        )
        cot_reasoning = cot_raw.content.strip()
        if not cot_reasoning:
            raise ValueError("empty cot reasoning")

        difficulty = heuristic_sql_difficulty(item["SQL"])
    except Exception as exc:  # noqa: BLE001
        log_item(index, total, "id=%s error: %s", record_id, exc)
        return 0, 1

    record = {
        "id": record_id,
        "db_id": item.get("db_id"),
        "schema": item["schema"],
        "question": item["question"],
        "SQL": item["SQL"],
        "prompt": training_prompt,
        "cot_reasoning": cot_reasoning,
        "difficulty": difficulty,
        "evidence": evidence,
        "model": config.model,
        "generated_at": now,
    }
    projected = project_record(
        record, MINIMUM_KEYS, EXTRA_KEYS, include_extra=include_extra_fields
    )
    wrote = write_record(config.output_files["text2sql"], projected, done)
    log_item(index, total, "wrote id=%s difficulty=%s", record_id, difficulty)
    return wrote, 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DataFlow Text2SQL refine pipeline (minimal quick run)"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_PROJECT_DIR / "io_data/config/text2sql_quick.yaml",
    )
    parser.add_argument("--include-extra-fields", action="store_true")
    parser.add_argument("--print-llm-io", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = bind_text2sql_run_dir(load_text2sql_config(args.config.resolve()))
    except Exception as exc:  # noqa: BLE001
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    setup_logging(config.run_log)
    seed = config.random_seed if config.random_seed is not None else random.randrange(2**31)
    random.seed(seed)
    logger.info("run_dir=%s model=%s seed=%d", config.output_dir, config.model, seed)

    try:
        items = load_text2sql_jsonl(config.seed)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load seed: %s", exc)
        return 1
    logger.info("loaded %d text2sql seed(s)", len(items))

    templates = {
        "prompt": load_text_prompt(config.prompt_text2sql_prompt_path),
        "cot": load_text_prompt(config.prompt_text2sql_cot_path),
    }
    client = make_client()
    done = (
        load_done_ids(config.output_files["text2sql"])
        if config.output_files["text2sql"].exists()
        else set()
    )
    if done:
        logger.info("resume existing text2sql records=%d", len(done))

    total = len(items)
    written_total = 0
    failures = 0

    def _run_one(job_index: int, item: dict[str, Any]) -> tuple[int, int]:
        return process_item(
            item,
            index=job_index,
            total=total,
            config=config,
            client=client,
            templates=templates,
            print_llm_io=args.print_llm_io,
            include_extra_fields=args.include_extra_fields,
            done=done,
        )

    if config.workers == 1:
        for job_index, item in enumerate(items, start=1):
            wrote, failed = _run_one(job_index, item)
            written_total += wrote
            failures += failed
    else:
        with ThreadPoolExecutor(max_workers=config.workers) as pool:
            futures = {
                pool.submit(_run_one, job_index, item): item
                for job_index, item in enumerate(items, start=1)
            }
            for future in as_completed(futures):
                wrote, failed = future.result()
                written_total += wrote
                failures += failed

    logger.info(
        "done written=%d failures=%d run_dir=%s",
        written_total,
        failures,
        config.output_dir,
    )
    if written_total == 0 and total > 0 and not done:
        return 1
    if failures > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
