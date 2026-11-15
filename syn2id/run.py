#!/usr/bin/env python3
"""syn2id: synthetic Context2ID / Query2ID data for generative retrieval (minimal quick run)."""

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

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.chunk import Chunk, chunk_documents, split_sentences  # noqa: E402
from lib.config import PipelineConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.io_utils import (  # noqa: E402
    append_jsonl,
    fill_prompt_template,
    format_metadata,
    load_corpus_jsonl,
    load_done_chunk_ids,
    load_done_preference_keys,
    load_done_sft_keys,
    load_jsonl_records,
    load_text_prompt,
)
from lib.parse import (  # noqa: E402
    keywords_to_identifier,
    parse_keywords,
    parse_preference_qa,
    parse_queries,
)
from lib.retrieve import IdentifierRetriever, select_hard_negative_pairs  # noqa: E402
from lib.sft_data import (  # noqa: E402
    interleave_sft,
    make_context2id_row,
    make_query2id_row,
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

MINIMUM_SFT_KEYS = (
    "row_index",
    "input",
    "output",
    "data_type",
    "query_type",
    "doc_id",
    "chunk_id",
)
EXTRA_SFT_KEYS = ("model", "generated_at", "identifier_keywords")
MINIMUM_PREF_KEYS = (
    "query",
    "answer",
    "positive_id",
    "negative_id",
    "positive_rank",
    "negative_rank",
)
EXTRA_PREF_KEYS = (
    "model",
    "generated_at",
    "positive_identifier",
    "negative_identifier",
)
MINIMUM_ID_KEYS = ("chunk_id", "doc_id", "identifier", "keywords")
EXTRA_ID_KEYS = ("model", "generated_at", "chunk_text")


def setup_logging(config: PipelineConfig) -> Path:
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
    *,
    minimum_keys: tuple[str, ...],
    extra_keys: tuple[str, ...],
    include_extra_fields: bool,
) -> dict[str, Any]:
    projected = {key: record[key] for key in minimum_keys if key in record}
    if include_extra_fields:
        for key in extra_keys:
            if key in record:
                projected[key] = record[key]
    return projected


def chat(
    client: OpenAI,
    *,
    config: PipelineConfig,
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


def write_locked(path: Path, record: dict[str, Any]) -> None:
    with _write_lock:
        append_jsonl(path, record)


def generate_identifiers(
    chunks: list[Chunk],
    *,
    config: PipelineConfig,
    client: OpenAI,
    template: str,
    include_extra_fields: bool,
    print_llm_io: bool,
) -> tuple[dict[str, dict[str, Any]], int, int]:
    logger.info("=== Stage: semantic identifiers ===")
    done = load_done_chunk_ids(config.identifiers_output)
    logger.info("Existing identifier rows: %d", len(done))

    pending = [c for c in chunks if c.chunk_id not in done]
    successes = 0
    failures = 0
    by_chunk: dict[str, dict[str, Any]] = {}

    # Load any prior rows into memory for later stages.
    for record in load_jsonl_records(config.identifiers_output):
        by_chunk[str(record["chunk_id"])] = record

    def _one(index: int, chunk: Chunk) -> tuple[str, dict[str, Any] | None, str | None]:
        log_item(
            index,
            len(chunks),
            "keywords chunk=%s preview=%r",
            chunk.chunk_id,
            preview_text(chunk.text),
        )
        prompt = fill_prompt_template(template, context=chunk.text)
        try:
            raw = chat(
                client,
                config=config,
                prompt=prompt,
                prompt_name="keywords",
                print_llm_io=print_llm_io,
            )
        except Exception as exc:  # noqa: BLE001
            return chunk.chunk_id, None, f"llm_error:{exc}"
        keywords = parse_keywords(raw)
        if not keywords:
            return chunk.chunk_id, None, "empty_keywords"
        try:
            identifier = keywords_to_identifier(keywords, chunk_id=chunk.chunk_id)
        except ValueError as exc:
            return chunk.chunk_id, None, f"identifier_error:{exc}"
        now = datetime.now(timezone.utc).isoformat()
        record = {
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "identifier": identifier,
            "keywords": keywords,
            "chunk_text": chunk.text,
            "model": config.model,
            "generated_at": now,
        }
        return chunk.chunk_id, record, None

    results: list[tuple[str, dict[str, Any] | None, str | None]] = []
    if config.workers == 1 or len(pending) <= 1:
        for i, chunk in enumerate(pending, start=1):
            results.append(_one(i, chunk))
    else:
        with ThreadPoolExecutor(max_workers=config.workers) as executor:
            futures = {
                executor.submit(_one, i, chunk): chunk
                for i, chunk in enumerate(pending, start=1)
            }
            for future in as_completed(futures):
                results.append(future.result())

    for chunk_id, record, reason in results:
        if record is None:
            failures += 1
            logger.warning("Identifier failed chunk=%s reason=%s", chunk_id, reason)
            continue
        projected = project_record(
            record,
            minimum_keys=MINIMUM_ID_KEYS,
            extra_keys=EXTRA_ID_KEYS,
            include_extra_fields=include_extra_fields,
        )
        write_locked(config.identifiers_output, projected)
        by_chunk[chunk_id] = record
        successes += 1
        done.add(chunk_id)

    logger.info(
        "Identifiers complete: new_successes=%d failures=%d total_ready=%d",
        successes,
        failures,
        len(by_chunk),
    )
    return by_chunk, successes, failures


def synthesize_query2id_for_chunk(
    chunk: Chunk,
    *,
    identifier: str,
    keywords: list[str],
    config: PipelineConfig,
    client: OpenAI,
    query_template: str,
    include_extra_fields: bool,
    print_llm_io: bool,
    index: int,
    total: int,
) -> tuple[list[dict[str, Any]], int, int]:
    rows: list[dict[str, Any]] = []
    failures = 0
    successes = 0
    now = datetime.now(timezone.utc).isoformat()

    # Chunk-level
    log_item(index, total, "chunk-level queries chunk=%s mc=%d", chunk.chunk_id, config.mc)
    prompt = fill_prompt_template(
        query_template,
        num_sequences=str(config.mc),
        context=chunk.text,
    )
    try:
        raw = chat(
            client,
            config=config,
            prompt=prompt,
            prompt_name="query_generation_chunk",
            print_llm_io=print_llm_io,
        )
        queries = parse_queries(raw, limit=config.mc)
        if not queries:
            failures += 1
            logger.warning("Empty chunk-level queries for %s", chunk.chunk_id)
        for query in queries:
            row = make_query2id_row(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                query=query,
                identifier=identifier,
                query_type="chunk",
            )
            row["model"] = config.model
            row["generated_at"] = now
            row["identifier_keywords"] = keywords
            rows.append(row)
            successes += 1
    except Exception as exc:  # noqa: BLE001
        failures += 1
        logger.warning("Chunk-level query LLM error %s: %s", chunk.chunk_id, exc)

    # Sentence-level
    sentences = split_sentences(chunk.text, max_sentences=config.max_sentences_per_chunk)
    for sent_i, sentence in enumerate(sentences):
        log_item(
            index,
            total,
            "sentence-level queries chunk=%s sent=%d ms=%d",
            chunk.chunk_id,
            sent_i,
            config.ms,
        )
        prompt = fill_prompt_template(
            query_template,
            num_sequences=str(config.ms),
            context=sentence,
        )
        try:
            raw = chat(
                client,
                config=config,
                prompt=prompt,
                prompt_name="query_generation_sentence",
                print_llm_io=print_llm_io,
            )
            queries = parse_queries(raw, limit=config.ms)
            if not queries:
                failures += 1
                logger.warning(
                    "Empty sentence-level queries for %s sent=%d",
                    chunk.chunk_id,
                    sent_i,
                )
                continue
            for query in queries:
                row = make_query2id_row(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    query=query,
                    identifier=identifier,
                    query_type="sentence",
                )
                row["model"] = config.model
                row["generated_at"] = now
                row["identifier_keywords"] = keywords
                rows.append(row)
                successes += 1
        except Exception as exc:  # noqa: BLE001
            failures += 1
            logger.warning(
                "Sentence-level query LLM error %s sent=%d: %s",
                chunk.chunk_id,
                sent_i,
                exc,
            )

    return rows, successes, failures


def synthesize_constraints(
    docs: list[dict],
    chunks_by_doc: dict[str, list[Chunk]],
    id_by_chunk: dict[str, dict[str, Any]],
    *,
    config: PipelineConfig,
    client: OpenAI,
    template: str,
    include_extra_fields: bool,
    print_llm_io: bool,
) -> tuple[list[dict[str, Any]], int, int]:
    logger.info("=== Stage: constraints-based Query2ID ===")
    rows: list[dict[str, Any]] = []
    successes = 0
    failures = 0
    now = datetime.now(timezone.utc).isoformat()

    for i, doc in enumerate(docs, start=1):
        doc_chunks = chunks_by_doc.get(doc["id"], [])
        if not doc_chunks:
            failures += 1
            logger.warning("No chunks for constraints doc=%s", doc["id"])
            continue
        first = doc_chunks[0]
        id_rec = id_by_chunk.get(first.chunk_id)
        if id_rec is None:
            failures += 1
            logger.warning("Missing identifier for constraints chunk=%s", first.chunk_id)
            continue
        metadata = format_metadata(doc)
        log_item(i, len(docs), "constraints queries doc=%s mi=%d", doc["id"], config.mi)
        prompt = fill_prompt_template(
            template,
            num_sequences=str(config.mi),
            metadata=metadata,
            context=first.text,
        )
        try:
            raw = chat(
                client,
                config=config,
                prompt=prompt,
                prompt_name="constraints_query",
                print_llm_io=print_llm_io,
            )
        except Exception as exc:  # noqa: BLE001
            failures += 1
            logger.warning("Constraints LLM error doc=%s: %s", doc["id"], exc)
            continue
        queries = parse_queries(raw, limit=config.mi)
        if not queries:
            failures += 1
            logger.warning("Empty constraints queries for doc=%s", doc["id"])
            continue
        for query in queries:
            row = make_query2id_row(
                chunk_id=first.chunk_id,
                doc_id=doc["id"],
                query=query,
                identifier=str(id_rec["identifier"]),
                query_type="constraints",
            )
            row["model"] = config.model
            row["generated_at"] = now
            row["identifier_keywords"] = id_rec.get("keywords", [])
            rows.append(row)
            successes += 1
    logger.info(
        "Constraints Query2ID: successes=%d failures=%d rows=%d",
        successes,
        failures,
        len(rows),
    )
    # include_extra_fields unused here; projection happens at write time
    _ = include_extra_fields
    return rows, successes, failures


def synthesize_preference_qa(
    chunks: list[Chunk],
    id_by_chunk: dict[str, dict[str, Any]],
    *,
    config: PipelineConfig,
    client: OpenAI,
    template: str,
    print_llm_io: bool,
) -> tuple[list[dict[str, Any]], int, int]:
    logger.info("=== Stage: preference query-answer pairs ===")
    items: list[dict[str, Any]] = []
    successes = 0
    failures = 0
    now = datetime.now(timezone.utc).isoformat()

    eligible = [c for c in chunks if c.chunk_id in id_by_chunk]
    for i, chunk in enumerate(eligible, start=1):
        log_item(
            i,
            len(eligible),
            "preference QA chunk=%s n=%d",
            chunk.chunk_id,
            config.preference_queries_per_chunk,
        )
        prompt = fill_prompt_template(
            template,
            num_sequences=str(config.preference_queries_per_chunk),
            context=chunk.text,
        )
        try:
            raw = chat(
                client,
                config=config,
                prompt=prompt,
                prompt_name="preference_qa",
                print_llm_io=print_llm_io,
            )
        except Exception as exc:  # noqa: BLE001
            failures += 1
            logger.warning("Preference QA LLM error %s: %s", chunk.chunk_id, exc)
            continue
        pairs = parse_preference_qa(
            raw, limit=config.preference_queries_per_chunk
        )
        if not pairs:
            failures += 1
            logger.warning("Empty preference QA for %s", chunk.chunk_id)
            continue
        for query, answer in pairs:
            items.append(
                {
                    "query": query,
                    "answer": answer,
                    "positive_id": chunk.chunk_id,
                    "model": config.model,
                    "generated_at": now,
                }
            )
            successes += 1
    logger.info(
        "Preference QA: successes=%d failures=%d pairs=%d",
        successes,
        failures,
        len(items),
    )
    return items, successes, failures


def mine_preference_pairs(
    qa_items: list[dict[str, Any]],
    id_by_chunk: dict[str, dict[str, Any]],
    *,
    config: PipelineConfig,
    include_extra_fields: bool,
) -> tuple[int, int, int]:
    logger.info("=== Stage: hard-negative mining ===")
    done = load_done_preference_keys(config.preference_output)
    logger.info("Existing preference pairs: %d", len(done))

    chunk_ids = list(id_by_chunk.keys())
    identifiers = [str(id_by_chunk[cid]["identifier"]) for cid in chunk_ids]
    retriever = IdentifierRetriever(chunk_ids, identifiers)

    written = 0
    skipped_top1 = 0
    failures = 0

    for i, item in enumerate(qa_items, start=1):
        query = str(item["query"])
        answer = str(item["answer"])
        positive_id = str(item["positive_id"])
        log_item(i, len(qa_items), "rank+select query=%r", preview_text(query))
        ranked = retriever.rank(query)
        pairs = select_hard_negative_pairs(
            query=query,
            answer=answer,
            positive_id=positive_id,
            ranked=ranked,
            top_k=config.top_k_negatives,
        )
        if not pairs:
            # Distinguish positive@1 vs missing positive.
            pos_rank = next(
                (c.rank for c in ranked if c.chunk_id == positive_id),
                None,
            )
            if pos_rank == 1:
                skipped_top1 += 1
                logger.info(
                    "[%d/%d] skip preference query (positive rank=1)",
                    i,
                    len(qa_items),
                )
            else:
                failures += 1
                logger.warning(
                    "[%d/%d] no hard negatives for query (pos_rank=%s)",
                    i,
                    len(qa_items),
                    pos_rank,
                )
            continue
        for pair in pairs:
            key = (pair.query, pair.positive_id, pair.negative_id)
            if key in done:
                continue
            record = {
                "query": pair.query,
                "answer": pair.answer,
                "positive_id": pair.positive_id,
                "negative_id": pair.negative_id,
                "positive_rank": pair.positive_rank,
                "negative_rank": pair.negative_rank,
                "positive_identifier": pair.positive_identifier,
                "negative_identifier": pair.negative_identifier,
                "model": item.get("model"),
                "generated_at": item.get("generated_at"),
            }
            projected = project_record(
                record,
                minimum_keys=MINIMUM_PREF_KEYS,
                extra_keys=EXTRA_PREF_KEYS,
                include_extra_fields=include_extra_fields,
            )
            write_locked(config.preference_output, projected)
            done.add(key)
            written += 1

    logger.info(
        "Hard-negative mining: written=%d skipped_positive_top1=%d failures=%d",
        written,
        skipped_top1,
        failures,
    )
    return written, skipped_top1, failures


def run_pipeline(
    config: PipelineConfig,
    *,
    include_extra_fields: bool,
    print_llm_io: bool,
) -> int:
    file_log_path = setup_logging(config)
    logger.info("Run log file: %s", file_log_path)
    logger.info("Run output dir: %s", config.output_dir)

    if config.random_seed is None:
        resolved_seed = random.SystemRandom().randint(0, 2**31 - 1)
        logger.info("RNG seed (auto-generated): %d", resolved_seed)
    else:
        resolved_seed = config.random_seed
        logger.info("RNG seed: %d", resolved_seed)
    _ = random.Random(resolved_seed)

    logger.info("=== Stage: load corpus ===")
    docs = load_corpus_jsonl(config.corpus)
    logger.info("Loaded %d documents from %s", len(docs), config.corpus)
    for i, doc in enumerate(docs, start=1):
        logger.info(
            "Doc [%d/%d] id=%s preview=%r",
            i,
            len(docs),
            doc["id"],
            preview_text(doc["text"]),
        )

    logger.info("=== Stage: chunk ===")
    chunks = chunk_documents(docs, chunk_size=config.chunk_size)
    logger.info("Created %d chunks (chunk_size=%d)", len(chunks), config.chunk_size)
    if not chunks:
        logger.error("No chunks produced from corpus")
        return 1

    chunks_by_doc: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        chunks_by_doc.setdefault(chunk.doc_id, []).append(chunk)

    templates = {
        "keywords": load_text_prompt(config.prompt_keywords_path),
        "query_generation": load_text_prompt(config.prompt_query_generation_path),
        "constraints_query": load_text_prompt(config.prompt_constraints_query_path),
        "preference_qa": load_text_prompt(config.prompt_preference_qa_path),
    }
    client = make_client()

    id_by_chunk, id_ok, id_fail = generate_identifiers(
        chunks,
        config=config,
        client=client,
        template=templates["keywords"],
        include_extra_fields=include_extra_fields,
        print_llm_io=print_llm_io,
    )
    if not id_by_chunk:
        logger.error("No identifiers available; cannot continue")
        return 1

    # Context2ID
    logger.info("=== Stage: Context2ID ===")
    context_rows: list[dict[str, Any]] = []
    for chunk in chunks:
        id_rec = id_by_chunk.get(chunk.chunk_id)
        if id_rec is None:
            continue
        row = make_context2id_row(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            chunk_text=chunk.text,
            identifier=str(id_rec["identifier"]),
        )
        row["model"] = id_rec.get("model")
        row["generated_at"] = id_rec.get("generated_at")
        row["identifier_keywords"] = id_rec.get("keywords", [])
        context_rows.append(row)
    logger.info("Context2ID rows: %d", len(context_rows))

    # Multi-granular Query2ID
    logger.info("=== Stage: multi-granular Query2ID ===")
    query_rows: list[dict[str, Any]] = []
    q_ok = 0
    q_fail = 0
    eligible_chunks = [c for c in chunks if c.chunk_id in id_by_chunk]
    for i, chunk in enumerate(eligible_chunks, start=1):
        id_rec = id_by_chunk[chunk.chunk_id]
        rows, ok, fail = synthesize_query2id_for_chunk(
            chunk,
            identifier=str(id_rec["identifier"]),
            keywords=list(id_rec.get("keywords") or []),
            config=config,
            client=client,
            query_template=templates["query_generation"],
            include_extra_fields=include_extra_fields,
            print_llm_io=print_llm_io,
            index=i,
            total=len(eligible_chunks),
        )
        query_rows.extend(rows)
        q_ok += ok
        q_fail += fail
    logger.info(
        "Multi-granular Query2ID: successes=%d failures=%d rows=%d",
        q_ok,
        q_fail,
        len(query_rows),
    )

    constraints_rows, c_ok, c_fail = synthesize_constraints(
        docs,
        chunks_by_doc,
        id_by_chunk,
        config=config,
        client=client,
        template=templates["constraints_query"],
        include_extra_fields=include_extra_fields,
        print_llm_io=print_llm_io,
    )
    query_rows.extend(constraints_rows)

    # Interleave + write SFT
    logger.info("=== Stage: interleave Context2ID + Query2ID ===")
    interleaved = interleave_sft(context_rows, query_rows)
    logger.info(
        "Interleaved SFT size=%d (context=%d query=%d)",
        len(interleaved),
        len(context_rows),
        len(query_rows),
    )
    done_sft = load_done_sft_keys(config.sft_output)
    sft_written = 0
    for row_index, row in enumerate(interleaved):
        if row_index in done_sft:
            continue
        row = dict(row)
        row["row_index"] = row_index
        projected = project_record(
            row,
            minimum_keys=MINIMUM_SFT_KEYS,
            extra_keys=EXTRA_SFT_KEYS,
            include_extra_fields=include_extra_fields,
        )
        write_locked(config.sft_output, projected)
        done_sft.add(row_index)
        sft_written += 1
    logger.info("SFT rows written this run: %d", sft_written)

    qa_items, qa_ok, qa_fail = synthesize_preference_qa(
        chunks,
        id_by_chunk,
        config=config,
        client=client,
        template=templates["preference_qa"],
        print_llm_io=print_llm_io,
    )
    pref_written, skipped_top1, pref_fail = mine_preference_pairs(
        qa_items,
        id_by_chunk,
        config=config,
        include_extra_fields=include_extra_fields,
    )

    logger.info("=== Stage: merge complete ===")
    logger.info(
        "Summary identifiers_ok=%d identifiers_fail=%d sft_written=%d "
        "query_ok=%d query_fail=%d constraints_ok=%d constraints_fail=%d "
        "pref_qa_ok=%d pref_qa_fail=%d pref_pairs=%d skipped_top1=%d pref_fail=%d",
        id_ok,
        id_fail,
        sft_written,
        q_ok,
        q_fail,
        c_ok,
        c_fail,
        qa_ok,
        qa_fail,
        pref_written,
        skipped_top1,
        pref_fail,
    )
    logger.info("Outputs under %s", config.output_dir)

    total_fail = id_fail + q_fail + c_fail + qa_fail + pref_fail
    # Prefer at least SFT data for a successful minimal run.
    if sft_written == 0 and not done_sft:
        logger.error("No SFT data written")
        return 1
    if total_fail > 0 and (id_ok + q_ok + c_ok + qa_ok + pref_written) == 0:
        logger.error("All synthesis attempts failed")
        return 1
    if total_fail > 0:
        logger.warning("Completed with some stage failures")
        return 1
    # Preference pairs may legitimately be empty if all positives rank #1.
    if pref_written == 0 and skipped_top1 > 0 and qa_ok > 0:
        logger.info(
            "No preference pairs (all positives ranked #1); SFT path still succeeded"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file")
    parser.add_argument(
        "--include-extra-fields",
        action="store_true",
        help="Include provenance fields in output JSONL",
    )
    parser.add_argument(
        "--print-llm-io",
        action="store_true",
        help="Print full LLM prompts and responses to stdout and the run log",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        config = bind_run_output_dir(config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    try:
        return run_pipeline(
            config,
            include_extra_fields=args.include_extra_fields,
            print_llm_io=args.print_llm_io,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
