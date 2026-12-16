#!/usr/bin/env python3
"""Synthetic Mixed Training data curation / synthesis (minimal quick run)."""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI

from lib.config import SyntheticMixedTrainingConfig, load_config
from lib.format_mix import (
    choose_one_to_one,
    format_focal_ar_training_text,
    format_qa_training_text,
    pack_with_eod,
    replay_count_for_mix,
    select_replay,
)
from lib.io_utils import (
    append_jsonl,
    fill_prompt_template,
    load_done_keys,
    load_jsonl_records,
    load_replay_jsonl,
    load_source_jsonl,
    load_text_prompt,
    preview_text,
)
from lib.parse import (
    parse_nonempty_generation,
    parse_qa_pairs,
    parse_strategies,
)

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

MINIMUM_OUTPUT_KEYS = ("id", "kind", "text")
EXTRA_OUTPUT_KEYS = (
    "source_id",
    "question",
    "strategy",
    "query",
    "doc_name",
    "company",
    "author",
    "model",
    "generated_at",
)


def setup_logging(config: SyntheticMixedTrainingConfig) -> Path:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    file_log_path = config.run_log.with_name(
        f"{config.run_log.stem}-{timestamp}{config.run_log.suffix}"
    )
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


def log_llm_io(kind: str, prompt_name: str, text: str, *, enabled: bool) -> None:
    if not enabled:
        return
    stage = prompt_name.upper()
    logger.info("=== %s %s BEGIN ===\n%s\n=== %s %s END ===", stage, kind, text, stage, kind)


def log_item(index: int, total: int, message: str, *args: object) -> None:
    with _log_lock:
        logger.info("[%d/%d] " + message, index, total, *args)


def project_output_record(record: dict, *, include_extra_fields: bool) -> dict:
    projected = {key: record[key] for key in MINIMUM_OUTPUT_KEYS}
    if include_extra_fields:
        for key in EXTRA_OUTPUT_KEYS:
            if key in record:
                projected[key] = record[key]
    return projected


def chat(
    client: OpenAI,
    *,
    prompt: str,
    model: str,
    temperature: float,
    max_tokens: int,
    top_p: float,
    reasoning: Any,
    prompt_name: str,
    print_llm_io: bool,
) -> str:
    log_llm_io("PROMPT", prompt_name, prompt, enabled=print_llm_io)
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
    }
    base_url = str(getattr(client, "base_url", "") or "")
    if _uses_openrouter_reasoning(base_url):
        reasoning_payload = normalize_openrouter_reasoning(reasoning)
        if reasoning_payload is not None:
            kwargs["extra_body"] = {"reasoning": reasoning_payload}
    else:
        effort = normalize_openai_reasoning_effort(reasoning)
        if effort is not None:
            kwargs["reasoning_effort"] = effort

    response = client.chat.completions.create(**kwargs)
    text = ""
    if response.choices:
        message = response.choices[0].message
        text = (message.content if message is not None else None) or ""
    log_llm_io("RESPONSE", prompt_name, text, enabled=print_llm_io)
    return text


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def generate_qa_pairs_for_doc(
    *,
    client: OpenAI,
    config: SyntheticMixedTrainingConfig,
    source: dict,
    template: str,
    print_llm_io: bool,
    index: int,
    total: int,
) -> tuple[list[dict], str | None]:
    prompt = fill_prompt_template(template, article=source["text"])
    try:
        raw = chat(
            client,
            prompt=prompt,
            model=config.model,
            temperature=config.qa_temperature,
            max_tokens=config.qa_max_tokens,
            top_p=config.qa_top_p,
            reasoning=config.reasoning,
            prompt_name=config.prompt_qa_pair_generation,
            print_llm_io=print_llm_io,
        )
        pairs = parse_qa_pairs(raw)[: config.qa_pairs_per_doc]
        if not pairs:
            raise ValueError("No Question/Answer pairs parsed")
    except Exception as exc:  # noqa: BLE001 - per-record failure
        log_item(
            index,
            total,
            "QA pair generation failed for %s: %s",
            source["id"],
            exc,
        )
        return [], str(exc)

    records: list[dict] = []
    for pair_index, pair in enumerate(pairs):
        records.append(
            {
                "source_id": source["id"],
                "pair_index": pair_index,
                "question": pair["question"],
                "draft_answer": pair["draft_answer"],
                "doc_name": source["doc_name"],
                "company": source["company"],
                "author": source["author"],
                "model": config.model,
                "generated_at": utc_now(),
            }
        )
    log_item(
        index,
        total,
        "QA pairs for %s: kept %d (%s)",
        source["id"],
        len(records),
        preview_text(records[0]["question"], max_len=SEED_PREVIEW_MAX_LEN),
    )
    return records, None


def generate_qa_response(
    *,
    client: OpenAI,
    config: SyntheticMixedTrainingConfig,
    source_by_id: dict[str, dict],
    pair: dict,
    template: str,
    print_llm_io: bool,
    index: int,
    total: int,
) -> tuple[dict | None, str | None]:
    source = source_by_id.get(pair["source_id"])
    if source is None:
        return None, f"Missing source document for {pair['source_id']}"
    prompt = fill_prompt_template(
        template,
        article=source["text"],
        question=pair["question"],
    )
    try:
        raw = chat(
            client,
            prompt=prompt,
            model=config.model,
            temperature=config.qa_temperature,
            max_tokens=config.qa_max_tokens,
            top_p=config.qa_top_p,
            reasoning=config.reasoning,
            prompt_name=config.prompt_qa_response,
            print_llm_io=print_llm_io,
        )
        response = parse_nonempty_generation(raw)
    except Exception as exc:  # noqa: BLE001
        log_item(
            index,
            total,
            "QA response failed for %s#%s: %s",
            pair["source_id"],
            pair["pair_index"],
            exc,
        )
        return None, str(exc)

    record = {
        "source_id": pair["source_id"],
        "pair_index": pair["pair_index"],
        "question": pair["question"],
        "draft_answer": pair.get("draft_answer", ""),
        "response": response,
        "doc_name": pair.get("doc_name", source["doc_name"]),
        "company": pair.get("company", source["company"]),
        "author": pair.get("author", source["author"]),
        "model": config.model,
        "generated_at": utc_now(),
    }
    log_item(
        index,
        total,
        "QA response for %s#%s ok (%s)",
        pair["source_id"],
        pair["pair_index"],
        preview_text(response, max_len=SEED_PREVIEW_MAX_LEN),
    )
    return record, None


def generate_strategies_for_doc(
    *,
    client: OpenAI,
    config: SyntheticMixedTrainingConfig,
    source: dict,
    template: str,
    print_llm_io: bool,
    index: int,
    total: int,
) -> tuple[list[dict], str | None]:
    prompt = fill_prompt_template(template, document=source["text"])
    try:
        raw = chat(
            client,
            prompt=prompt,
            model=config.model,
            temperature=config.doc_temperature,
            max_tokens=config.doc_max_tokens,
            top_p=config.doc_top_p,
            reasoning=config.reasoning,
            prompt_name=config.prompt_ar_strategies,
            print_llm_io=print_llm_io,
        )
        strategies = parse_strategies(raw, max_strategies=config.strategies_per_doc)
        if not strategies:
            raise ValueError("No strategies parsed")
    except Exception as exc:  # noqa: BLE001
        log_item(
            index,
            total,
            "AR strategies failed for %s: %s",
            source["id"],
            exc,
        )
        return [], str(exc)

    records: list[dict] = []
    for strategy_index, strategy in enumerate(strategies):
        records.append(
            {
                "source_id": source["id"],
                "strategy_index": strategy_index,
                "strategy": strategy,
                "doc_name": source["doc_name"],
                "company": source["company"],
                "author": source["author"],
                "model": config.model,
                "generated_at": utc_now(),
            }
        )
    log_item(
        index,
        total,
        "AR strategies for %s: kept %d (%s)",
        source["id"],
        len(records),
        preview_text(records[0]["strategy"], max_len=SEED_PREVIEW_MAX_LEN),
    )
    return records, None


def generate_focal_doc(
    *,
    client: OpenAI,
    config: SyntheticMixedTrainingConfig,
    source: dict,
    strategy_record: dict,
    question: str,
    query_index: int,
    template: str,
    print_llm_io: bool,
    index: int,
    total: int,
) -> tuple[dict | None, str | None]:
    prompt = fill_prompt_template(
        template,
        document=source["text"],
        strategy=strategy_record["strategy"],
        query=question,
    )
    try:
        raw = chat(
            client,
            prompt=prompt,
            model=config.model,
            temperature=config.doc_temperature,
            max_tokens=config.doc_max_tokens,
            top_p=config.doc_top_p,
            reasoning=config.reasoning,
            prompt_name=config.prompt_focal_rewrite_ar,
            print_llm_io=print_llm_io,
        )
        synthetic_document = parse_nonempty_generation(raw)
    except Exception as exc:  # noqa: BLE001
        log_item(
            index,
            total,
            "Focal rewrite failed for %s#%s: %s",
            source["id"],
            query_index,
            exc,
        )
        return None, str(exc)

    record = {
        "source_id": source["id"],
        "strategy_index": strategy_record["strategy_index"],
        "query_index": query_index,
        "strategy": strategy_record["strategy"],
        "query": question,
        "synthetic_document": synthetic_document,
        "doc_name": source["doc_name"],
        "company": source["company"],
        "author": source["author"],
        "model": config.model,
        "generated_at": utc_now(),
    }
    log_item(
        index,
        total,
        "Focal AR for %s#%s ok (%s)",
        source["id"],
        query_index,
        preview_text(synthetic_document, max_len=SEED_PREVIEW_MAX_LEN),
    )
    return record, None


def run_stage_map(
    *,
    items: list[Any],
    workers: int,
    fn,
) -> list[Any]:
    if not items:
        return []
    if workers <= 1 or len(items) == 1:
        return [fn(item, index) for index, item in enumerate(items, start=1)]
    results: list[Any] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(fn, item, index): index - 1
            for index, item in enumerate(items, start=1)
        }
        for future in as_completed(future_map):
            results[future_map[future]] = future.result()
    return results


def build_mixed_output(
    *,
    config: SyntheticMixedTrainingConfig,
    qa_responses: list[dict],
    focal_docs: list[dict],
    replay_docs: list[dict],
    rng: random.Random,
    include_extra_fields: bool,
) -> tuple[list[dict], int, int, int]:
    qa_chosen, doc_chosen = choose_one_to_one(qa_responses, focal_docs, rng=rng)
    logger.info(
        "1:1 mix selection: qa=%d focal_ar=%d (from qa=%d focal_ar=%d)",
        len(qa_chosen),
        len(doc_chosen),
        len(qa_responses),
        len(focal_docs),
    )

    mixed: list[dict] = []
    for pair in qa_chosen:
        text = format_qa_training_text(
            doc_name=str(pair.get("doc_name", pair["source_id"])),
            company=str(pair.get("company", "")),
            author=str(pair.get("author", "")),
            question=pair["question"],
            response=pair["response"],
        )
        record = {
            "id": f"qa::{pair['source_id']}::{pair['pair_index']}",
            "kind": "qa",
            "text": text,
            "source_id": pair["source_id"],
            "question": pair["question"],
            "doc_name": pair.get("doc_name", ""),
            "company": pair.get("company", ""),
            "author": pair.get("author", ""),
            "model": pair.get("model", config.model),
            "generated_at": pair.get("generated_at", utc_now()),
        }
        mixed.append(project_output_record(record, include_extra_fields=include_extra_fields))

    for doc in doc_chosen:
        text = format_focal_ar_training_text(
            strategy=doc["strategy"],
            doc_name=str(doc.get("doc_name", doc["source_id"])),
            company=str(doc.get("company", "")),
            synthetic_document=doc["synthetic_document"],
        )
        record = {
            "id": f"focal_ar::{doc['source_id']}::{doc['strategy_index']}::{doc['query_index']}",
            "kind": "focal_ar",
            "text": text,
            "source_id": doc["source_id"],
            "strategy": doc["strategy"],
            "query": doc["query"],
            "doc_name": doc.get("doc_name", ""),
            "company": doc.get("company", ""),
            "author": doc.get("author", ""),
            "model": doc.get("model", config.model),
            "generated_at": doc.get("generated_at", utc_now()),
        }
        mixed.append(project_output_record(record, include_extra_fields=include_extra_fields))

    n_replay = replay_count_for_mix(
        synthetic_count=len(mixed),
        replay_ratio=config.replay_ratio,
    )
    replay_chosen = select_replay(replay_docs, count=n_replay, rng=rng)
    for replay in replay_chosen:
        record = {
            "id": f"replay::{replay['id']}",
            "kind": "replay",
            "text": replay["text"],
            "source_id": replay["id"],
            "generated_at": utc_now(),
        }
        mixed.append(project_output_record(record, include_extra_fields=include_extra_fields))

    rng.shuffle(mixed)
    qa_count = sum(1 for row in mixed if row["kind"] == "qa")
    doc_count = sum(1 for row in mixed if row["kind"] == "focal_ar")
    replay_count = sum(1 for row in mixed if row["kind"] == "replay")
    logger.info(
        "Mixed corpus before packing: total=%d qa=%d focal_ar=%d replay=%d",
        len(mixed),
        qa_count,
        doc_count,
        replay_count,
    )

    if not config.pack_sequences:
        return mixed, qa_count, doc_count, replay_count

    packed_texts = pack_with_eod(
        [row["text"] for row in mixed],
        sequence_length_chars=config.sequence_length_chars,
        eod_delimiter=config.eod_delimiter,
    )
    packed_rows: list[dict] = []
    for pack_index, text in enumerate(packed_texts):
        record = {
            "id": f"packed::{pack_index}",
            "kind": "packed",
            "text": text,
            "generated_at": utc_now(),
        }
        packed_rows.append(
            project_output_record(record, include_extra_fields=include_extra_fields)
        )
    logger.info(
        "Packed %d instances into %d sequences (char length=%d)",
        len(mixed),
        len(packed_rows),
        config.sequence_length_chars,
    )
    return packed_rows, qa_count, doc_count, replay_count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file")
    parser.add_argument(
        "--include-extra-fields",
        action="store_true",
        help="Include provenance fields in final mixed output JSONL",
    )
    parser.add_argument(
        "--print-llm-io",
        action="store_true",
        help="Print full LLM prompts and responses to stdout and the run log",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    file_log_path = setup_logging(config)
    logger.info("Run log: %s", file_log_path)
    logger.info("Loading source documents from %s", config.seed_data)

    try:
        sources = load_source_jsonl(config.seed_data)
        replay_docs = load_replay_jsonl(config.replay_data)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    logger.info("Loaded %d source docs and %d replay docs", len(sources), len(replay_docs))
    source_by_id = {doc["id"]: doc for doc in sources}
    client = make_client()
    rng = random.Random(config.random_seed)

    failures = 0

    # Stage 2: QA pairs
    qa_pair_template = load_text_prompt(config.prompt_qa_pair_generation_path)
    done_qa_pairs = load_done_keys(
        config.qa_pairs_output, key_fields=("source_id", "pair_index")
    )
    # Resume: skip a source if any QA pairs already exist for it.
    sources_with_pairs = {sid for sid, _ in done_qa_pairs}
    pending_sources = [source for source in sources if source["id"] not in sources_with_pairs]
    logger.info(
        "Stage QA pairs: pending=%d already=%d",
        len(pending_sources),
        len(sources_with_pairs),
    )

    def qa_pair_job(source: dict, index: int) -> tuple[list[dict], str | None]:
        return generate_qa_pairs_for_doc(
            client=client,
            config=config,
            source=source,
            template=qa_pair_template,
            print_llm_io=args.print_llm_io,
            index=index,
            total=len(pending_sources),
        )

    for records, error in run_stage_map(
        items=pending_sources, workers=config.workers, fn=qa_pair_job
    ):
        if error:
            failures += 1
            continue
        with _write_lock:
            for record in records:
                append_jsonl(config.qa_pairs_output, record)

    qa_pairs = load_jsonl_records(config.qa_pairs_output)
    logger.info("QA pairs available: %d", len(qa_pairs))

    # Stage 3: explained responses
    qa_response_template = load_text_prompt(config.prompt_qa_response_path)
    done_responses = load_done_keys(
        config.qa_responses_output, key_fields=("source_id", "pair_index")
    )
    pending_pairs = [
        pair
        for pair in qa_pairs
        if (pair["source_id"], pair["pair_index"]) not in done_responses
    ]
    logger.info(
        "Stage QA responses: pending=%d already=%d",
        len(pending_pairs),
        len(done_responses),
    )

    def qa_response_job(pair: dict, index: int) -> tuple[dict | None, str | None]:
        return generate_qa_response(
            client=client,
            config=config,
            source_by_id=source_by_id,
            pair=pair,
            template=qa_response_template,
            print_llm_io=args.print_llm_io,
            index=index,
            total=len(pending_pairs),
        )

    for record, error in run_stage_map(
        items=pending_pairs, workers=config.workers, fn=qa_response_job
    ):
        if error or record is None:
            failures += 1
            continue
        with _write_lock:
            append_jsonl(config.qa_responses_output, record)

    qa_responses = load_jsonl_records(config.qa_responses_output)
    logger.info("QA responses available: %d", len(qa_responses))

    # Stage 4: AR strategies
    strategy_template = load_text_prompt(config.prompt_ar_strategies_path)
    done_strategies = load_done_keys(
        config.strategies_output, key_fields=("source_id", "strategy_index")
    )
    sources_with_strategies = {sid for sid, _ in done_strategies}
    pending_strategy_sources = [
        source for source in sources if source["id"] not in sources_with_strategies
    ]
    logger.info(
        "Stage AR strategies: pending=%d already=%d",
        len(pending_strategy_sources),
        len(sources_with_strategies),
    )

    def strategy_job(source: dict, index: int) -> tuple[list[dict], str | None]:
        return generate_strategies_for_doc(
            client=client,
            config=config,
            source=source,
            template=strategy_template,
            print_llm_io=args.print_llm_io,
            index=index,
            total=len(pending_strategy_sources),
        )

    for records, error in run_stage_map(
        items=pending_strategy_sources, workers=config.workers, fn=strategy_job
    ):
        if error:
            failures += 1
            continue
        with _write_lock:
            for record in records:
                append_jsonl(config.strategies_output, record)

    strategies = load_jsonl_records(config.strategies_output)
    logger.info("AR strategies available: %d", len(strategies))

    # Stage 5: Focal Rewriting
    focal_template = load_text_prompt(config.prompt_focal_rewrite_ar_path)
    done_focal = load_done_keys(
        config.focal_docs_output,
        key_fields=("source_id", "strategy_index", "query_index"),
    )
    strategies_by_source: dict[str, list[dict]] = {}
    for row in strategies:
        strategies_by_source.setdefault(row["source_id"], []).append(row)
    questions_by_source: dict[str, list[dict]] = {}
    for row in qa_pairs:
        questions_by_source.setdefault(row["source_id"], []).append(row)

    focal_jobs: list[tuple[dict, dict, str, int]] = []
    for source in sources:
        source_strategies = strategies_by_source.get(source["id"], [])
        source_questions = questions_by_source.get(source["id"], [])
        if not source_strategies or not source_questions:
            logger.warning(
                "Skipping focal rewrite for %s (strategies=%d questions=%d)",
                source["id"],
                len(source_strategies),
                len(source_questions),
            )
            continue
        for query_index in range(min(config.focal_docs_per_source, len(source_questions))):
            strategy_record = source_strategies[query_index % len(source_strategies)]
            key = (source["id"], strategy_record["strategy_index"], query_index)
            if key in done_focal:
                continue
            question = source_questions[query_index]["question"]
            focal_jobs.append((source, strategy_record, question, query_index))

    logger.info("Stage Focal Rewriting: pending=%d already=%d", len(focal_jobs), len(done_focal))

    def focal_job(
        item: tuple[dict, dict, str, int], index: int
    ) -> tuple[dict | None, str | None]:
        source, strategy_record, question, query_index = item
        return generate_focal_doc(
            client=client,
            config=config,
            source=source,
            strategy_record=strategy_record,
            question=question,
            query_index=query_index,
            template=focal_template,
            print_llm_io=args.print_llm_io,
            index=index,
            total=len(focal_jobs),
        )

    for record, error in run_stage_map(
        items=focal_jobs, workers=config.workers, fn=focal_job
    ):
        if error or record is None:
            failures += 1
            continue
        with _write_lock:
            append_jsonl(config.focal_docs_output, record)

    focal_docs = load_jsonl_records(config.focal_docs_output)
    logger.info("Focal AR docs available: %d", len(focal_docs))

    if not qa_responses or not focal_docs:
        logger.error(
            "Cannot mix: qa_responses=%d focal_docs=%d",
            len(qa_responses),
            len(focal_docs),
        )
        return 1

    # Stages 6–7: format + mix (+ optional pack)
    if config.output.exists():
        config.output.unlink()
    mixed_rows, qa_count, doc_count, replay_count = build_mixed_output(
        config=config,
        qa_responses=qa_responses,
        focal_docs=focal_docs,
        replay_docs=replay_docs,
        rng=rng,
        include_extra_fields=args.include_extra_fields,
    )
    for row in mixed_rows:
        append_jsonl(config.output, row)

    logger.info("Wrote %d mixed training rows to %s", len(mixed_rows), config.output)
    logger.info(
        "Mix summary: qa=%d focal_ar=%d replay=%d failures=%d",
        qa_count,
        doc_count,
        replay_count,
        failures,
    )

    if failures > 0:
        return 1
    if not mixed_rows:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
