#!/usr/bin/env python3
"""Active Reading: two-stage strategy → instantiation data synthesis (minimal quick run)."""

from __future__ import annotations

import argparse
import json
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

from lib.config import ActiveReadingConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.instantiate import build_instantiate_prompt, clean_instantiated_text  # noqa: E402
from lib.io_utils import (  # noqa: E402
    append_jsonl,
    load_done_synthetic_keys,
    load_jsonl_records,
    load_seed_jsonl,
    load_text_prompt,
    write_json,
    write_jsonl,
)
from lib.mix import build_mixture  # noqa: E402
from lib.parse import parse_agnostic_strategies, parse_specific_strategies  # noqa: E402
from lib.strategies import build_strategy_prompt, load_strategy_template  # noqa: E402

logger = logging.getLogger(__name__)
_log_lock = threading.Lock()
_write_lock = threading.Lock()

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
FILE_LOG_LEVEL = "DEBUG"
SEED_PREVIEW_MAX_LEN = 80
STRATEGY_PREVIEW_MAX_LEN = 120
TEXT_PREVIEW_MAX_LEN = 100
DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_REASONING_EFFORTS = frozenset({"low", "medium", "high", "minimal", "none"})

# Intermediate artifacts written under the run dir (fixed names; not config keys).
LOADED_DOCUMENTS_NAME = "loaded_documents.jsonl"
LOADED_REPLAY_NAME = "loaded_replay.jsonl"
STRATEGY_RAW_NAME = "strategy_raw.jsonl"
INSTANTIATE_RAW_NAME = "instantiate_raw.jsonl"
RUN_SUMMARY_NAME = "run_summary.json"

MINIMUM_STRATEGY_KEYS = ("id", "source_id", "strategy_index", "strategy", "mode")
EXTRA_STRATEGY_KEYS = ("questions_preview", "model", "generated_at")
MINIMUM_SYNTHETIC_KEYS = ("id", "source_id", "strategy_index", "strategy", "text")
EXTRA_SYNTHETIC_KEYS = ("model", "generated_at", "mode")
MINIMUM_MIXTURE_KEYS = ("id", "text", "source_type")
EXTRA_MIXTURE_KEYS = ("source_id", "strategy_index")


def setup_logging(config: ActiveReadingConfig) -> Path:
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


def text_stats(text: str) -> dict[str, int]:
    stripped = text.strip()
    words = stripped.split()
    return {
        "chars": len(stripped),
        "words": len(words),
        "lines": stripped.count("\n") + 1 if stripped else 0,
    }


def log_llm_io(kind: str, prompt_name: str, text: str, *, enabled: bool) -> None:
    if not enabled:
        return
    stage = prompt_name.upper()
    logger.info("=== %s %s BEGIN ===\n%s\n=== %s %s END ===", stage, kind, text, stage, kind)


def log_item(index: int, total: int, message: str, *args: Any) -> None:
    with _log_lock:
        logger.info("[%d/%d] " + message, index, total, *args)


def snapshot_seed_records(records: list[dict]) -> list[dict]:
    """Lightweight seed snapshot for intermediate JSONL (id + text stats + preview)."""
    rows: list[dict] = []
    for record in records:
        stats = text_stats(record["text"])
        rows.append(
            {
                "id": record["id"],
                "chars": stats["chars"],
                "words": stats["words"],
                "lines": stats["lines"],
                "preview": preview_text(record["text"]),
                "text": record["text"],
            }
        )
    return rows


def project_record(
    record: dict,
    keys: tuple[str, ...],
    extra: tuple[str, ...],
    *,
    include_extra: bool,
) -> dict:
    projected = {key: record[key] for key in keys}
    if include_extra:
        for key in extra:
            if key in record:
                projected[key] = record[key]
    return projected


def chat(
    client: OpenAI,
    *,
    prompt: str,
    config: ActiveReadingConfig,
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


def generate_strategies_for_doc(
    *,
    client: OpenAI,
    config: ActiveReadingConfig,
    doc: dict,
    strategy_template: str,
    index: int,
    total: int,
    print_llm_io: bool,
    include_extra_fields: bool,
) -> tuple[list[dict], dict]:
    """Return (kept strategy records, raw/debug record for strategy_raw.jsonl)."""
    doc_id = doc["id"]
    chunk = doc["text"]
    mode = config.strategy_mode
    chunk_stats = text_stats(chunk)
    prompt = build_strategy_prompt(strategy_template, chunk=chunk)
    log_item(
        index,
        total,
        "strategy_gen id=%s mode=%s chars=%d words=%d prompt_chars=%d preview=%r",
        doc_id,
        mode,
        chunk_stats["chars"],
        chunk_stats["words"],
        len(prompt),
        preview_text(chunk),
    )

    debug: dict[str, Any] = {
        "source_id": doc_id,
        "mode": mode,
        "chunk_chars": chunk_stats["chars"],
        "prompt_chars": len(prompt),
        "raw_response": "",
        "raw_chars": 0,
        "heading_count": 0,
        "kept": 0,
        "truncated": False,
        "marker_found": None,
        "questions_preview": "",
        "strategies_preview": [],
        "ok": False,
        "error": None,
    }

    try:
        raw = chat(
            client,
            prompt=prompt,
            config=config,
            prompt_name=f"strategy_{mode}",
            print_llm_io=print_llm_io,
        )
    except Exception as exc:
        logger.exception("[%d/%d] strategy_gen failed id=%s", index, total, doc_id)
        debug["error"] = f"{type(exc).__name__}: {exc}"
        return [], debug

    debug["raw_response"] = raw
    debug["raw_chars"] = len(raw)
    logger.debug(
        "[%d/%d] strategy_gen id=%s raw_chars=%d raw_preview=%r",
        index,
        total,
        doc_id,
        len(raw),
        preview_text(raw, max_len=TEXT_PREVIEW_MAX_LEN),
    )

    questions_preview = ""
    marker_found: bool | None = None
    if mode == "specific":
        questions_block, strategies, heading_count, marker_found = parse_specific_strategies(
            raw, limit=config.strategies_per_doc
        )
        questions_preview = preview_text(questions_block, max_len=200)
        debug["marker_found"] = marker_found
        debug["questions_preview"] = questions_preview
        if not marker_found:
            logger.info(
                "[%d/%d] strategy_gen id=%s: <start_strategies> missing; "
                "using all ## blocks as strategies",
                index,
                total,
                doc_id,
            )
    else:
        strategies, heading_count = parse_agnostic_strategies(
            raw, limit=config.strategies_per_doc
        )

    debug["heading_count"] = heading_count
    debug["truncated"] = heading_count > len(strategies)
    debug["strategies_preview"] = [
        preview_text(s, max_len=STRATEGY_PREVIEW_MAX_LEN) for s in strategies
    ]

    if not strategies:
        logger.warning(
            "[%d/%d] no strategies parsed id=%s heading_count=%d raw_chars=%d",
            index,
            total,
            doc_id,
            heading_count,
            len(raw),
        )
        debug["error"] = "zero_strategies_after_parse"
        return [], debug

    now = datetime.now(timezone.utc).isoformat()
    records: list[dict] = []
    for strategy_index, strategy in enumerate(strategies):
        record = {
            "id": f"{doc_id}__s{strategy_index}",
            "source_id": doc_id,
            "strategy_index": strategy_index,
            "strategy": strategy,
            "mode": mode,
            "questions_preview": questions_preview,
            "model": config.model,
            "generated_at": now,
        }
        records.append(
            project_record(
                record,
                MINIMUM_STRATEGY_KEYS,
                EXTRA_STRATEGY_KEYS,
                include_extra=include_extra_fields,
            )
        )
        log_item(
            index,
            total,
            "strategy_gen id=%s kept_strategy[%d] chars=%d preview=%r",
            doc_id,
            strategy_index,
            len(strategy),
            preview_text(strategy, max_len=STRATEGY_PREVIEW_MAX_LEN),
        )

    debug["kept"] = len(records)
    debug["ok"] = True
    log_item(
        index,
        total,
        "strategy_gen id=%s heading_count=%d kept=%d truncated=%s raw_chars=%d",
        doc_id,
        heading_count,
        len(records),
        debug["truncated"],
        len(raw),
    )
    return records, debug


def instantiate_one(
    *,
    client: OpenAI,
    config: ActiveReadingConfig,
    strategy_rec: dict,
    source_text: str,
    instantiate_template: str,
    index: int,
    total: int,
    print_llm_io: bool,
    include_extra_fields: bool,
) -> tuple[dict | None, dict]:
    """Return (synthetic record or None, raw/debug record for instantiate_raw.jsonl)."""
    source_id = strategy_rec["source_id"]
    strategy_index = strategy_rec["strategy_index"]
    strategy = strategy_rec["strategy"]
    prompt = build_instantiate_prompt(
        instantiate_template, strategy=strategy, chunk=source_text
    )
    log_item(
        index,
        total,
        "instantiate source_id=%s strategy_index=%d strategy_chars=%d "
        "chunk_chars=%d prompt_chars=%d preview=%r",
        source_id,
        strategy_index,
        len(strategy),
        len(source_text),
        len(prompt),
        preview_text(strategy, max_len=STRATEGY_PREVIEW_MAX_LEN),
    )

    debug: dict[str, Any] = {
        "source_id": source_id,
        "strategy_index": strategy_index,
        "strategy_preview": preview_text(strategy, max_len=STRATEGY_PREVIEW_MAX_LEN),
        "prompt_chars": len(prompt),
        "raw_response": "",
        "raw_chars": 0,
        "cleaned_chars": 0,
        "preamble_stripped": False,
        "text_preview": "",
        "ok": False,
        "error": None,
    }

    try:
        raw = chat(
            client,
            prompt=prompt,
            config=config,
            prompt_name="instantiate",
            print_llm_io=print_llm_io,
        )
    except Exception as exc:
        logger.exception(
            "[%d/%d] instantiate failed source_id=%s strategy_index=%d",
            index,
            total,
            source_id,
            strategy_index,
        )
        debug["error"] = f"{type(exc).__name__}: {exc}"
        return None, debug

    debug["raw_response"] = raw
    debug["raw_chars"] = len(raw)
    text, preamble_stripped = clean_instantiated_text(raw)
    debug["preamble_stripped"] = preamble_stripped
    debug["cleaned_chars"] = len(text)
    debug["text_preview"] = preview_text(text, max_len=TEXT_PREVIEW_MAX_LEN)

    if not text:
        logger.warning(
            "[%d/%d] empty instantiate source_id=%s strategy_index=%d raw_chars=%d",
            index,
            total,
            source_id,
            strategy_index,
            len(raw),
        )
        debug["error"] = "empty_after_cleanup"
        return None, debug

    now = datetime.now(timezone.utc).isoformat()
    record = {
        "id": f"{source_id}__ar{strategy_index}",
        "source_id": source_id,
        "strategy_index": strategy_index,
        "strategy": strategy,
        "text": text,
        "mode": strategy_rec.get("mode", config.strategy_mode),
        "model": config.model,
        "generated_at": now,
    }
    projected = project_record(
        record,
        MINIMUM_SYNTHETIC_KEYS,
        EXTRA_SYNTHETIC_KEYS,
        include_extra=include_extra_fields,
    )
    debug["ok"] = True
    log_item(
        index,
        total,
        "instantiate ok source_id=%s strategy_index=%d raw_chars=%d "
        "cleaned_chars=%d preamble_stripped=%s preview=%r",
        source_id,
        strategy_index,
        len(raw),
        len(text),
        preamble_stripped,
        preview_text(text, max_len=TEXT_PREVIEW_MAX_LEN),
    )
    return projected, debug


def write_completion_jsonl(synthetic_docs: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for doc in synthetic_docs:
            row = {
                "prompt": f"<|active_reading|>{doc.get('id', '')}",
                "completion": doc["text"],
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(config: ActiveReadingConfig, *, print_llm_io: bool, include_extra_fields: bool) -> int:
    log_path = setup_logging(config)
    logger.info("=== Active Reading quick run starting ===")
    logger.info("run_dir=%s", config.output_dir)
    logger.info("run_log=%s", log_path)
    logger.info("print_llm_io=%s include_extra_fields=%s", print_llm_io, include_extra_fields)
    logger.info(
        "model=%s temperature=%s max_tokens=%d reasoning=%s",
        config.model,
        config.temperature,
        config.max_tokens,
        config.reasoning,
    )
    logger.info(
        "strategy_mode=%s strategies_per_doc=%d replay_mix_ratio=%s workers=%d random_seed=%d",
        config.strategy_mode,
        config.strategies_per_doc,
        config.replay_mix_ratio,
        config.workers,
        config.random_seed,
    )
    logger.info("documents=%s", config.documents)
    logger.info("replay=%s", config.replay)
    logger.info(
        "prompts: agnostic=%s specific=%s instantiate=%s",
        config.prompt_strategy_agnostic.name,
        config.prompt_strategy_specific.name,
        config.prompt_instantiate.name,
    )

    # --- Stage 1: load ---
    logger.info("=== Stage 1: load source documents + replay ===")
    documents = load_seed_jsonl(config.documents)
    if config.replay.exists():
        replay = load_seed_jsonl(config.replay)
    else:
        logger.warning("Replay file missing (%s); using empty replay pool", config.replay)
        replay = []

    logger.info(
        "Loaded documents=%d from %s; replay=%d from %s",
        len(documents),
        config.documents,
        len(replay),
        config.replay if config.replay.exists() else "(missing)",
    )
    for i, doc in enumerate(documents, start=1):
        stats = text_stats(doc["text"])
        logger.info(
            "Doc [%d/%d] id=%s chars=%d words=%d lines=%d preview=%r",
            i,
            len(documents),
            doc["id"],
            stats["chars"],
            stats["words"],
            stats["lines"],
            preview_text(doc["text"]),
        )
    for i, doc in enumerate(replay, start=1):
        stats = text_stats(doc["text"])
        logger.info(
            "Replay [%d/%d] id=%s chars=%d words=%d lines=%d preview=%r",
            i,
            len(replay),
            doc["id"],
            stats["chars"],
            stats["words"],
            stats["lines"],
            preview_text(doc["text"]),
        )

    loaded_docs_path = config.output_dir / LOADED_DOCUMENTS_NAME
    loaded_replay_path = config.output_dir / LOADED_REPLAY_NAME
    write_jsonl(loaded_docs_path, snapshot_seed_records(documents))
    write_jsonl(loaded_replay_path, snapshot_seed_records(replay))
    logger.info(
        "Stage 1 intermediates: %s (%d rows), %s (%d rows)",
        loaded_docs_path.name,
        len(documents),
        loaded_replay_path.name,
        len(replay),
    )

    strategy_template = load_strategy_template(
        mode=config.strategy_mode,
        agnostic_path=config.prompt_strategy_agnostic,
        specific_path=config.prompt_strategy_specific,
    )
    instantiate_template = load_text_prompt(config.prompt_instantiate)
    logger.info(
        "Loaded templates: strategy_chars=%d instantiate_chars=%d",
        len(strategy_template),
        len(instantiate_template),
    )
    client = make_client()

    # --- Stage 2: strategy generation ---
    logger.info("=== Stage 2: strategy generation (%s) ===", config.strategy_mode)
    strategy_records: list[dict] = []
    strategy_raw_rows: list[dict] = []
    strategy_failures = 0
    with ThreadPoolExecutor(max_workers=config.workers) as pool:
        futures = {
            pool.submit(
                generate_strategies_for_doc,
                client=client,
                config=config,
                doc=doc,
                strategy_template=strategy_template,
                index=i,
                total=len(documents),
                print_llm_io=print_llm_io,
                include_extra_fields=include_extra_fields,
            ): doc["id"]
            for i, doc in enumerate(documents, start=1)
        }
        for future in as_completed(futures):
            doc_id = futures[future]
            try:
                rows, debug = future.result()
            except Exception as exc:
                logger.exception("strategy worker crashed id=%s", doc_id)
                strategy_failures += 1
                strategy_raw_rows.append(
                    {
                        "source_id": doc_id,
                        "mode": config.strategy_mode,
                        "ok": False,
                        "error": f"worker_crash: {type(exc).__name__}: {exc}",
                        "raw_response": "",
                        "kept": 0,
                    }
                )
                continue
            strategy_raw_rows.append(debug)
            if not rows:
                strategy_failures += 1
                continue
            strategy_records.extend(rows)

    strategy_raw_path = config.output_dir / STRATEGY_RAW_NAME
    write_jsonl(strategy_raw_path, strategy_raw_rows)
    write_jsonl(config.strategies_output, strategy_records)
    logger.info(
        "Stage 2 done: strategies=%d failures=%d heading_total=%d -> %s",
        len(strategy_records),
        strategy_failures,
        sum(int(r.get("heading_count") or 0) for r in strategy_raw_rows),
        config.strategies_output,
    )
    logger.info(
        "Stage 2 intermediate: %s (%d rows; ok=%d)",
        strategy_raw_path.name,
        len(strategy_raw_rows),
        sum(1 for r in strategy_raw_rows if r.get("ok")),
    )
    if not strategy_records:
        write_json(
            config.output_dir / RUN_SUMMARY_NAME,
            {
                "status": "aborted",
                "reason": "no_strategies",
                "documents": len(documents),
                "replay": len(replay),
                "strategy_failures": strategy_failures,
                "strategies": 0,
            },
        )
        logger.error("No strategies generated; aborting")
        return 1

    # --- Stage 3: instantiation ---
    logger.info("=== Stage 3: data instantiation ===")
    text_by_id = {doc["id"]: doc["text"] for doc in documents}
    done_keys = load_done_synthetic_keys(config.synthetic_output)
    pending = [
        rec
        for rec in strategy_records
        if (rec["source_id"], rec["strategy_index"]) not in done_keys
    ]
    skipped = len(strategy_records) - len(pending)
    logger.info(
        "instantiate pending=%d resume_skipped=%d existing_keys=%d",
        len(pending),
        skipped,
        len(done_keys),
    )
    if skipped:
        for source_id, strategy_index in sorted(done_keys):
            if any(
                rec["source_id"] == source_id and rec["strategy_index"] == strategy_index
                for rec in strategy_records
            ):
                logger.info(
                    "resume skip source_id=%s strategy_index=%d",
                    source_id,
                    strategy_index,
                )

    instantiate_failures = 0
    new_synthetic: list[dict] = []
    instantiate_raw_rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=config.workers) as pool:
        futures = {
            pool.submit(
                instantiate_one,
                client=client,
                config=config,
                strategy_rec=rec,
                source_text=text_by_id[rec["source_id"]],
                instantiate_template=instantiate_template,
                index=i,
                total=len(pending),
                print_llm_io=print_llm_io,
                include_extra_fields=include_extra_fields,
            ): (rec["source_id"], rec["strategy_index"])
            for i, rec in enumerate(pending, start=1)
        }
        for future in as_completed(futures):
            key = futures[future]
            try:
                result, debug = future.result()
            except Exception as exc:
                logger.exception("instantiate worker crashed key=%s", key)
                instantiate_failures += 1
                instantiate_raw_rows.append(
                    {
                        "source_id": key[0],
                        "strategy_index": key[1],
                        "ok": False,
                        "error": f"worker_crash: {type(exc).__name__}: {exc}",
                        "raw_response": "",
                    }
                )
                continue
            instantiate_raw_rows.append(debug)
            if result is None:
                instantiate_failures += 1
                continue
            with _write_lock:
                append_jsonl(config.synthetic_output, result)
                new_synthetic.append(result)

    instantiate_raw_path = config.output_dir / INSTANTIATE_RAW_NAME
    write_jsonl(instantiate_raw_path, instantiate_raw_rows)
    all_synthetic = load_jsonl_records(config.synthetic_output)
    syn_chars = sum(len(str(r.get("text") or "")) for r in all_synthetic)
    logger.info(
        "Stage 3 done: synthetic_total=%d new=%d failures=%d total_chars=%d -> %s",
        len(all_synthetic),
        len(new_synthetic),
        instantiate_failures,
        syn_chars,
        config.synthetic_output,
    )
    logger.info(
        "Stage 3 intermediate: %s (%d rows; ok=%d preamble_stripped=%d)",
        instantiate_raw_path.name,
        len(instantiate_raw_rows),
        sum(1 for r in instantiate_raw_rows if r.get("ok")),
        sum(1 for r in instantiate_raw_rows if r.get("preamble_stripped")),
    )
    for i, doc in enumerate(all_synthetic, start=1):
        stats = text_stats(str(doc.get("text") or ""))
        logger.info(
            "Synthetic [%d/%d] id=%s source_id=%s strategy_index=%s chars=%d words=%d preview=%r",
            i,
            len(all_synthetic),
            doc.get("id"),
            doc.get("source_id"),
            doc.get("strategy_index"),
            stats["chars"],
            stats["words"],
            preview_text(str(doc.get("text") or ""), max_len=TEXT_PREVIEW_MAX_LEN),
        )
    if not all_synthetic:
        write_json(
            config.output_dir / RUN_SUMMARY_NAME,
            {
                "status": "aborted",
                "reason": "no_synthetic",
                "documents": len(documents),
                "replay": len(replay),
                "strategies": len(strategy_records),
                "strategy_failures": strategy_failures,
                "instantiate_failures": instantiate_failures,
                "synthetic": 0,
            },
        )
        logger.error("No synthetic documents produced; aborting")
        return 1

    # --- Stage 4: mixture + completion ---
    logger.info("=== Stage 4: replay mixture + completion export ===")
    mixture, mix_stats = build_mixture(
        synthetic_docs=all_synthetic,
        replay_docs=replay,
        replay_mix_ratio=config.replay_mix_ratio,
    )
    logger.info(
        "mix math: syn=%d replay_pool=%d ratio=%s -> target_replay=%d "
        "(formula round(syn * r / (1-r)); min 1 if r>0 and pool non-empty)",
        mix_stats["synthetic_count"],
        mix_stats["replay_pool"],
        mix_stats["replay_mix_ratio"],
        mix_stats["target_replay"],
    )
    if mix_stats.get("skipped_reason"):
        logger.info("mix skipped_reason=%s", mix_stats["skipped_reason"])

    mixture_rows: list[dict] = []
    with config.mixture_output.open("w", encoding="utf-8") as handle:
        for row in mixture:
            projected = project_record(
                row,
                MINIMUM_MIXTURE_KEYS,
                EXTRA_MIXTURE_KEYS,
                include_extra=include_extra_fields,
            )
            mixture_rows.append(projected)
            handle.write(json.dumps(projected, ensure_ascii=False) + "\n")
    write_completion_jsonl(all_synthetic, config.completion_output)

    for i, row in enumerate(mixture_rows, start=1):
        stats = text_stats(str(row.get("text") or ""))
        logger.info(
            "Mixture [%d/%d] id=%s source_type=%s chars=%d preview=%r",
            i,
            len(mixture_rows),
            row.get("id"),
            row.get("source_type"),
            stats["chars"],
            preview_text(str(row.get("text") or ""), max_len=TEXT_PREVIEW_MAX_LEN),
        )

    replay_n = mix_stats["replay_included"]
    logger.info(
        "Stage 4 done: mixture=%d (ar=%d replay=%d actual_replay_ratio=%.3f) "
        "completion_rows=%d -> %s / %s",
        mix_stats["mixture_total"],
        mix_stats["synthetic_count"],
        replay_n,
        mix_stats["actual_replay_ratio"],
        len(all_synthetic),
        config.mixture_output.name,
        config.completion_output.name,
    )

    failed = strategy_failures + instantiate_failures
    summary = {
        "status": "ok" if not failed else "completed_with_failures",
        "run_dir": str(config.output_dir),
        "model": config.model,
        "strategy_mode": config.strategy_mode,
        "strategies_per_doc": config.strategies_per_doc,
        "replay_mix_ratio": config.replay_mix_ratio,
        "counts": {
            "documents": len(documents),
            "replay_pool": len(replay),
            "strategies": len(strategy_records),
            "strategy_failures": strategy_failures,
            "synthetic_total": len(all_synthetic),
            "synthetic_new": len(new_synthetic),
            "instantiate_failures": instantiate_failures,
            "mixture_total": mix_stats["mixture_total"],
            "mixture_replay": replay_n,
            "completion": len(all_synthetic),
        },
        "mix_stats": mix_stats,
        "artifacts": {
            "loaded_documents": LOADED_DOCUMENTS_NAME,
            "loaded_replay": LOADED_REPLAY_NAME,
            "strategy_raw": STRATEGY_RAW_NAME,
            "strategies": config.strategies_output.name,
            "instantiate_raw": INSTANTIATE_RAW_NAME,
            "synthetic": config.synthetic_output.name,
            "mixture": config.mixture_output.name,
            "completion": config.completion_output.name,
            "run_log": config.run_log.name,
            "run_summary": RUN_SUMMARY_NAME,
        },
    }
    summary_path = config.output_dir / RUN_SUMMARY_NAME
    write_json(summary_path, summary)
    logger.info("Wrote run summary -> %s", summary_path)

    if failed:
        logger.error("Completed with failures=%d", failed)
        return 1
    logger.info("=== Active Reading quick run finished OK ===")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Active Reading data curation / synthesis (minimal quick run)"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_PROJECT_DIR / "io_data" / "config" / "quick.yaml",
        help="Path to YAML config",
    )
    parser.add_argument(
        "--print-llm-io",
        action="store_true",
        help="Print full LLM prompts and responses to stdout and the run log",
    )
    parser.add_argument(
        "--include-extra-fields",
        action="store_true",
        help="Include provenance fields (model, generated_at, …) in JSONL outputs",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_config(args.config.resolve())
        config = bind_run_output_dir(config)
    except Exception as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1
    try:
        return run(
            config,
            print_llm_io=args.print_llm_io,
            include_extra_fields=args.include_extra_fields,
        )
    except Exception as exc:
        logger.exception("Fatal error: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
