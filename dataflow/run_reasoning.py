#!/usr/bin/env python3
"""DataFlow UC3: math QA difficulty + category + CoT enhancement (minimal quick run)."""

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

from lib.config import bind_reasoning_run_dir, load_reasoning_config  # noqa: E402
from lib.io_utils import (  # noqa: E402
    append_jsonl,
    fill_prompt_template,
    load_done_ids,
    load_math_qa_jsonl,
    load_text_prompt,
    project_record,
)
from lib.llm_utils import chat, make_client, preview_text  # noqa: E402
from lib.logging_utils import setup_logging  # noqa: E402
from lib.parse import (  # noqa: E402
    golden_answer_matches,
    parse_category,
    parse_difficulty_rating,
)

logger = logging.getLogger(__name__)
_log_lock = threading.Lock()
_write_lock = threading.Lock()

MINIMUM_KEYS = (
    "id",
    "instruction",
    "question_difficulty",
    "primary_category",
    "secondary_category",
    "generated_cot",
)
EXTRA_KEYS = ("golden_answer", "source", "gt_match", "model", "generated_at")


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

    question = item["instruction"]
    log_item(index, total, "id=%s preview=%r", record_id, preview_text(question))
    now = datetime.now(timezone.utc).isoformat()

    try:
        diff_prompt = fill_prompt_template(templates["difficulty"], question=question)
        diff_raw = chat(
            client,
            model=config.model,
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            prompt=diff_prompt,
            prompt_name="math_difficulty",
            print_llm_io=print_llm_io,
        )
        difficulty = parse_difficulty_rating(diff_raw.content)

        cat_prompt = fill_prompt_template(templates["category"], question=question)
        cat_raw = chat(
            client,
            model=config.model,
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            prompt=cat_prompt,
            prompt_name="math_category",
            print_llm_io=print_llm_io,
        )
        categories = parse_category(cat_raw.content)

        ans_prompt = fill_prompt_template(templates["answer"], question=question)
        ans_raw = chat(
            client,
            model=config.model,
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            prompt=ans_prompt,
            prompt_name="math_answer",
            print_llm_io=print_llm_io,
        )
        cot = ans_raw.content.strip()
        if not cot:
            raise ValueError("empty CoT answer")

        golden = item.get("golden_answer")
        gt_match = None
        if isinstance(golden, str) and golden.strip():
            gt_match = golden_answer_matches(cot, golden)
            if config.require_gt_match and not gt_match:
                log_item(index, total, "id=%s drop gt mismatch", record_id)
                return 0, 0
    except Exception as exc:  # noqa: BLE001
        log_item(index, total, "id=%s error: %s", record_id, exc)
        return 0, 1

    record = {
        "id": record_id,
        "instruction": question,
        "question_difficulty": difficulty,
        "primary_category": categories["primary_category"],
        "secondary_category": categories["secondary_category"],
        "generated_cot": cot,
        "golden_answer": golden,
        "source": item.get("source"),
        "gt_match": gt_match,
        "model": config.model,
        "generated_at": now,
    }
    projected = project_record(
        record, MINIMUM_KEYS, EXTRA_KEYS, include_extra=include_extra_fields
    )
    wrote = write_record(config.output_files["enhanced"], projected, done)
    log_item(index, total, "wrote id=%s difficulty=%s", record_id, difficulty)
    return wrote, 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DataFlow reasoning enhancement pipeline (minimal quick run)"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_PROJECT_DIR / "io_data/config/reasoning_quick.yaml",
    )
    parser.add_argument("--include-extra-fields", action="store_true")
    parser.add_argument("--print-llm-io", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = bind_reasoning_run_dir(load_reasoning_config(args.config.resolve()))
    except Exception as exc:  # noqa: BLE001
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    setup_logging(config.run_log)
    seed = config.random_seed if config.random_seed is not None else random.randrange(2**31)
    random.seed(seed)
    logger.info("run_dir=%s model=%s seed=%d", config.output_dir, config.model, seed)

    try:
        items = load_math_qa_jsonl(config.math_qa)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load math_qa: %s", exc)
        return 1
    logger.info("loaded %d math item(s)", len(items))

    templates = {
        "difficulty": load_text_prompt(config.prompt_math_difficulty_path),
        "category": load_text_prompt(config.prompt_math_category_path),
        "answer": load_text_prompt(config.prompt_math_answer_path),
    }
    client = make_client()
    done = (
        load_done_ids(config.output_files["enhanced"])
        if config.output_files["enhanced"].exists()
        else set()
    )
    if done:
        logger.info("resume existing enhanced records=%d", len(done))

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
