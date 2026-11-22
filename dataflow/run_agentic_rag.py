#!/usr/bin/env python3
"""DataFlow UC5: atomic agentic-RAG QA synthesis (minimal quick run)."""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.config import bind_agentic_rag_run_dir, load_agentic_rag_config  # noqa: E402
from lib.io_utils import (  # noqa: E402
    append_jsonl,
    fill_prompt_template,
    load_done_ids,
    load_rag_docs_jsonl,
    load_text_prompt,
    project_record,
)
from lib.llm_utils import chat, make_client, preview_text  # noqa: E402
from lib.logging_utils import setup_logging  # noqa: E402
from lib.parse import (  # noqa: E402
    parse_cleaned_qa,
    parse_conclusions,
    parse_content_identifier,
    parse_generated_question,
    parse_recall_score,
    token_f1,
)

logger = logging.getLogger(__name__)
_write_lock = threading.Lock()

MINIMUM_KEYS = (
    "id",
    "doc_id",
    "content_identifier",
    "conclusion",
    "R",
    "question",
    "refined_answer",
    "llm_score",
    "golden_doc_score",
)
EXTRA_KEYS = (
    "original_answer",
    "answer_without_doc",
    "answer_with_doc",
    "token_f1",
    "model",
    "generated_at",
)


def write_record(path: Path, record: dict[str, Any], done: set[str]) -> int:
    record_id = str(record["id"])
    with _write_lock:
        if record_id in done:
            return 0
        append_jsonl(path, record)
        done.add(record_id)
    return 1


def process_doc(
    doc: dict[str, Any],
    *,
    config: Any,
    client: Any,
    templates: dict[str, str],
    print_llm_io: bool,
    include_extra_fields: bool,
    done: set[str],
) -> tuple[int, int]:
    written = 0
    failures = 0
    now = datetime.now(timezone.utc).isoformat()
    logger.info("doc=%s preview=%r", doc["id"], preview_text(doc["contents"]))

    try:
        id_prompt = fill_prompt_template(templates["identifier"], input=doc["contents"])
        id_raw = chat(
            client,
            model=config.model,
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            prompt=id_prompt,
            prompt_name="rag_identifier",
            print_llm_io=print_llm_io,
        )
        identifier = parse_content_identifier(id_raw.content)

        conc_prompt = fill_prompt_template(templates["conclusion"], input=doc["contents"])
        conc_raw = chat(
            client,
            model=config.model,
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            prompt=conc_prompt,
            prompt_name="rag_conclusion",
            print_llm_io=print_llm_io,
        )
        conclusions = parse_conclusions(conc_raw.content, max_items=config.max_per_task)
    except Exception as exc:  # noqa: BLE001
        logger.error("doc=%s identifier/conclusion error: %s", doc["id"], exc)
        return 0, 1

    questions_written = 0
    for c_index, conclusion in enumerate(conclusions):
        if questions_written >= config.max_question:
            break
        record_id = f"{doc['id']}__q{c_index}"
        if record_id in done:
            logger.info("skip existing id=%s", record_id)
            questions_written += 1
            continue
        try:
            q_prompt = fill_prompt_template(
                templates["question"],
                identifier=identifier,
                relation=conclusion["R"],
                conclusion=conclusion["conclusion"],
            )
            q_raw = chat(
                client,
                model=config.model,
                temperature=config.temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                prompt=q_prompt,
                prompt_name="rag_question",
                print_llm_io=print_llm_io,
            )
            question = parse_generated_question(q_raw.content)

            clean_payload = json.dumps(
                {
                    "question": question,
                    "original_answer": conclusion["conclusion"],
                },
                ensure_ascii=False,
            )
            clean_prompt = fill_prompt_template(templates["clean_qa"], input=clean_payload)
            clean_raw = chat(
                client,
                model=config.model,
                temperature=config.temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                prompt=clean_prompt,
                prompt_name="rag_clean_qa",
                print_llm_io=print_llm_io,
            )
            cleaned = parse_cleaned_qa(clean_raw.content)
            refined = cleaned["refined_answer"]

            # Answer WITHOUT doc → keep if score < 1 (needs retrieval).
            no_doc_prompt = fill_prompt_template(
                templates["answer"], input=cleaned["question"]
            )
            no_doc_raw = chat(
                client,
                model=config.model,
                temperature=config.temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                prompt=no_doc_prompt,
                prompt_name="rag_answer",
                print_llm_io=print_llm_io,
            )
            answer_without = no_doc_raw.content.strip()
            recall_prompt = fill_prompt_template(
                templates["recall"],
                golden_answer=refined,
                llm_answer=answer_without,
            )
            recall_raw = chat(
                client,
                model=config.model,
                temperature=config.temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                prompt=recall_prompt,
                prompt_name="rag_recall_score",
                print_llm_io=print_llm_io,
            )
            llm_score = parse_recall_score(recall_raw.content)
            if llm_score >= 1:
                logger.info(
                    "drop id=%s llm_score=%d (answerable without doc)",
                    record_id,
                    llm_score,
                )
                continue

            # Answer WITH doc → keep if score >= 1.
            with_doc_prompt = fill_prompt_template(
                templates["golden_doc"],
                golden_doc=doc["contents"],
                question=cleaned["question"],
            )
            with_doc_raw = chat(
                client,
                model=config.model,
                temperature=config.temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                prompt=with_doc_prompt,
                prompt_name="rag_golden_doc_answer",
                print_llm_io=print_llm_io,
            )
            answer_with = with_doc_raw.content.strip()
            golden_recall_prompt = fill_prompt_template(
                templates["recall"],
                golden_answer=refined,
                llm_answer=answer_with,
            )
            golden_recall_raw = chat(
                client,
                model=config.model,
                temperature=config.temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                prompt=golden_recall_prompt,
                prompt_name="rag_recall_score",
                print_llm_io=print_llm_io,
            )
            golden_doc_score = parse_recall_score(golden_recall_raw.content)
            if golden_doc_score < 1:
                logger.info(
                    "drop id=%s golden_doc_score=%d (fails with doc)",
                    record_id,
                    golden_doc_score,
                )
                continue

            f1 = (
                token_f1(answer_with, refined)
                if config.compute_token_f1
                else None
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("doc=%s qa %s error: %s", doc["id"], record_id, exc)
            failures += 1
            continue

        record = {
            "id": record_id,
            "doc_id": doc["id"],
            "content_identifier": identifier,
            "conclusion": conclusion["conclusion"],
            "R": conclusion["R"],
            "question": cleaned["question"],
            "original_answer": cleaned.get("original_answer", conclusion["conclusion"]),
            "refined_answer": refined,
            "answer_without_doc": answer_without,
            "answer_with_doc": answer_with,
            "llm_score": llm_score,
            "golden_doc_score": golden_doc_score,
            "token_f1": f1,
            "model": config.model,
            "generated_at": now,
        }
        projected = project_record(
            record, MINIMUM_KEYS, EXTRA_KEYS, include_extra=include_extra_fields
        )
        wrote = write_record(config.output_files["agentic_qa"], projected, done)
        written += wrote
        questions_written += 1
        logger.info(
            "wrote id=%s llm_score=%d golden_doc_score=%d",
            record_id,
            llm_score,
            golden_doc_score,
        )

    if questions_written == 0 and written == 0:
        logger.warning("doc=%s produced no kept agentic QA after filters", doc["id"])
    return written, failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DataFlow agentic RAG atomic QA pipeline (minimal quick run)"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_PROJECT_DIR / "io_data/config/agentic_rag_quick.yaml",
    )
    parser.add_argument("--include-extra-fields", action="store_true")
    parser.add_argument("--print-llm-io", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = bind_agentic_rag_run_dir(load_agentic_rag_config(args.config.resolve()))
    except Exception as exc:  # noqa: BLE001
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    setup_logging(config.run_log)
    seed = config.random_seed if config.random_seed is not None else random.randrange(2**31)
    random.seed(seed)
    logger.info("run_dir=%s model=%s seed=%d", config.output_dir, config.model, seed)

    try:
        docs = load_rag_docs_jsonl(config.rag_docs)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load rag_docs: %s", exc)
        return 1
    logger.info("loaded %d rag doc(s)", len(docs))

    templates = {
        "identifier": load_text_prompt(config.prompt_rag_identifier_path),
        "conclusion": load_text_prompt(config.prompt_rag_conclusion_path),
        "question": load_text_prompt(config.prompt_rag_question_path),
        "clean_qa": load_text_prompt(config.prompt_rag_clean_qa_path),
        "answer": load_text_prompt(config.prompt_rag_answer_path),
        "recall": load_text_prompt(config.prompt_rag_recall_score_path),
        "golden_doc": load_text_prompt(config.prompt_rag_golden_doc_answer_path),
    }
    client = make_client()
    done = (
        load_done_ids(config.output_files["agentic_qa"])
        if config.output_files["agentic_qa"].exists()
        else set()
    )
    if done:
        logger.info("resume existing agentic_qa records=%d", len(done))

    written_total = 0
    failures = 0
    for doc in docs:
        wrote, failed = process_doc(
            doc,
            config=config,
            client=client,
            templates=templates,
            print_llm_io=args.print_llm_io,
            include_extra_fields=args.include_extra_fields,
            done=done,
        )
        written_total += wrote
        failures += failed

    logger.info(
        "done written=%d failures=%d run_dir=%s",
        written_total,
        failures,
        config.output_dir,
    )
    if written_total == 0 and not done:
        return 1
    if failures > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
