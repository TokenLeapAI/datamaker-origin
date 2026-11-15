#!/usr/bin/env python3
"""GainRAG: synthesize gain signals for selector distillation (minimal quick run)."""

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

from lib.config import PipelineConfig, bind_run_output_dir, load_config
from lib.filter import filter_gain_items
from lib.gain import contrastive_ppl_proxy
from lib.io_utils import (
    append_jsonl,
    fill_prompt_template,
    load_done_queries,
    load_qa_retrieved_jsonl,
    load_text_prompt,
)
from lib.metrics import em_max_over_ground_truths, f1_max_over_ground_truths
from lib.prompts import (
    build_prompt_with_retrieval,
    build_prompt_without_retrieval,
)
from lib.selector_format import to_selector_record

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
SYSTEM_PROMPT = (
    "You are a helpful, respectful and honest assistant. "
    "Always answer as helpfully as possible, while being factually coherent."
)

MINIMUM_SELECTOR_KEYS = (
    "query",
    "pos",
    "neg",
    "pos_scores",
    "neg_scores",
    "prompt",
)
EXTRA_SELECTOR_KEYS = ("model", "generated_at", "answers", "id")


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


def project_selector_record(
    record: dict[str, Any],
    *,
    include_extra_fields: bool,
) -> dict[str, Any]:
    projected = {key: record[key] for key in MINIMUM_SELECTOR_KEYS if key in record}
    if include_extra_fields:
        for key in EXTRA_SELECTOR_KEYS:
            if key in record and record[key] is not None:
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
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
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


def synthesize_one(
    seed: dict[str, Any],
    *,
    index: int,
    total: int,
    config: PipelineConfig,
    client: OpenAI,
    pseudo_template: str,
    print_llm_io: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    """Run Algorithm 1 for one QA item: pseudo → answers → gain."""
    question = seed["question"]
    answers = seed["answers"]
    log_item(index, total, "start id=%s question=%r", seed["id"], preview_text(question))

    # Stage: pseudo-passage
    pseudo_prompt = fill_prompt_template(pseudo_template, question=question)
    try:
        pseudo_text = chat(
            client,
            config=config,
            prompt=pseudo_prompt,
            prompt_name="pseudo_passage",
            print_llm_io=print_llm_io,
        ).strip()
    except Exception as exc:  # noqa: BLE001
        log_item(index, total, "pseudo LLM error: %s", exc)
        return None, f"pseudo_llm_error:{exc}"
    if not pseudo_text:
        log_item(index, total, "pseudo empty")
        return None, "pseudo_empty"
    log_item(index, total, "pseudo=%r", preview_text(pseudo_text))

    ctxs = seed["ctxs"][: config.top_k_passages]
    passages: list[dict[str, Any]] = []
    for ctx in ctxs:
        passages.append(
            {
                "title": ctx["title"],
                "text": ctx["text"],
                "has_answer": bool(ctx.get("hasanswer", False)),
                "retrieval_score": ctx.get("score"),
                "is_pseudo": False,
            }
        )
    passages.append(
        {
            "title": "",
            "text": pseudo_text,
            "has_answer": False,
            "retrieval_score": None,
            "is_pseudo": True,
        }
    )

    prompt_standard = build_prompt_without_retrieval(question, task=config.task)
    for passage in passages:
        passage["prompt_retrieved"] = build_prompt_with_retrieval(
            question,
            title=str(passage["title"]),
            text=str(passage["text"]),
            task=config.task,
        )

    # Stage: no-retrieval baseline answer
    try:
        answer_without = chat(
            client,
            config=config,
            prompt=prompt_standard,
            prompt_name="answer_without_retrieval",
            print_llm_io=print_llm_io,
        ).strip()
    except Exception as exc:  # noqa: BLE001
        log_item(index, total, "no-retrieval LLM error: %s", exc)
        return None, f"no_retrieval_llm_error:{exc}"
    em_without = em_max_over_ground_truths(answer_without, answers, regex=True)
    f1_without = f1_max_over_ground_truths(answer_without, answers)
    log_item(
        index,
        total,
        "without_retrieval EM=%d F1=%.3f answer=%r",
        em_without,
        f1_without,
        preview_text(answer_without),
    )

    # Stage: per-passage answers + gain
    for p_idx, passage in enumerate(passages):
        label = "pseudo" if passage["is_pseudo"] else f"ctx{p_idx}"
        try:
            generated = chat(
                client,
                config=config,
                prompt=str(passage["prompt_retrieved"]),
                prompt_name=f"answer_with_{label}",
                print_llm_io=print_llm_io,
            ).strip()
        except Exception as exc:  # noqa: BLE001
            log_item(index, total, "passage %s LLM error: %s", label, exc)
            return None, f"passage_llm_error:{label}:{exc}"
        em = em_max_over_ground_truths(generated, answers, regex=True)
        f1 = f1_max_over_ground_truths(generated, answers)
        ppl_cd = contrastive_ppl_proxy(
            f1_with=f1,
            f1_without=f1_without,
            alpha=config.alpha,
        )
        passage["generated_answer"] = generated
        passage["EM_with_retrieval"] = em
        passage["F1_with_retrieval"] = f1
        passage["PPL_CD"] = ppl_cd
        log_item(
            index,
            total,
            "passage %s EM=%d F1=%.3f PPL_CD=%.4f answer=%r",
            label,
            em,
            f1,
            ppl_cd,
            preview_text(generated),
        )

    now = datetime.now(timezone.utc).isoformat()
    record: dict[str, Any] = {
        "id": seed["id"],
        "question": question,
        "answers": answers,
        "prompt_standard": prompt_standard,
        "passages": passages,
        "EM_without_retrieval": em_without,
        "F1_without_retrieval": f1_without,
        "answer_without_retrieval": answer_without,
        "model": config.model,
        "generated_at": now,
        "alpha": config.alpha,
        "task": config.task,
    }
    log_item(index, total, "gain synthesis ok passages=%d", len(passages))
    return record, None


def run_pipeline(
    config: PipelineConfig,
    *,
    include_extra_fields: bool,
    print_llm_io: bool,
) -> int:
    file_log_path = setup_logging(config)
    logger.info("Run log file: %s", file_log_path)
    logger.info("Output directory: %s", config.output_dir)

    logger.info("=== Stage: load seed QA + retrieved passages ===")
    seeds = load_qa_retrieved_jsonl(config.seed_data)
    logger.info("Loaded %d seed records from %s", len(seeds), config.seed_data)
    for i, seed in enumerate(seeds, start=1):
        logger.info(
            "Seed [%d/%d] id=%s ctxs=%d question=%r",
            i,
            len(seeds),
            seed["id"],
            min(len(seed["ctxs"]), config.top_k_passages),
            preview_text(seed["question"]),
        )

    if config.random_seed is None:
        resolved_seed = random.SystemRandom().randint(0, 2**31 - 1)
        logger.info("RNG seed (auto-generated): %d", resolved_seed)
    else:
        resolved_seed = config.random_seed
        logger.info("RNG seed: %d", resolved_seed)
    _ = random.Random(resolved_seed)

    pseudo_template = load_text_prompt(config.prompt_pseudo_passage_path)
    client = make_client()

    logger.info("=== Stage: synthesize gain signals (pseudo → answers → PPL_CD) ===")
    synthesized: list[dict[str, Any]] = []
    failures = 0
    pending = list(enumerate(seeds))

    def _worker(idx: int, seed: dict[str, Any]) -> tuple[int, dict[str, Any] | None, str | None]:
        record, reason = synthesize_one(
            seed,
            index=idx + 1,
            total=len(seeds),
            config=config,
            client=client,
            pseudo_template=pseudo_template,
            print_llm_io=print_llm_io,
        )
        return idx, record, reason

    results: list[tuple[int, dict[str, Any] | None, str | None]] = []
    if config.workers == 1 or len(pending) == 1:
        for idx, seed in pending:
            results.append(_worker(idx, seed))
    else:
        with ThreadPoolExecutor(max_workers=config.workers) as executor:
            futures = [executor.submit(_worker, idx, seed) for idx, seed in pending]
            for future in as_completed(futures):
                results.append(future.result())

    for idx, record, reason in sorted(results, key=lambda row: row[0]):
        if record is not None:
            synthesized.append(record)
        else:
            failures += 1
            logger.debug("Synthesis failure idx=%d reason=%s", idx, reason)

    logger.info(
        "Synthesis complete: ok=%d failures=%d",
        len(synthesized),
        failures,
    )

    logger.info("=== Stage: filter by best-passage EM ===")
    kept, dropped = filter_gain_items(synthesized)
    logger.info(
        "Filter: kept=%d dropped=%d (best PPL_CD must have EM=1)",
        len(kept),
        len(dropped),
    )
    for item in dropped:
        logger.info("Dropped id=%s question=%r", item.get("id"), preview_text(item["question"]))

    logger.info("=== Stage: write gain signals ===")
    for item in kept:
        with _write_lock:
            append_jsonl(config.gain_output, item)
    logger.info("Wrote %d gain-signal rows to %s", len(kept), config.gain_output)

    logger.info("=== Stage: convert to selector training format ===")
    done = load_done_queries(config.selector_output)
    written = 0
    for item in kept:
        selector_row = to_selector_record(item)
        selector_row["id"] = item.get("id")
        selector_row["answers"] = item.get("answers")
        selector_row["model"] = item.get("model")
        selector_row["generated_at"] = item.get("generated_at")
        query = selector_row["query"]
        if query in done:
            logger.info("Skip existing query=%r", preview_text(query))
            continue
        projected = project_selector_record(
            selector_row,
            include_extra_fields=include_extra_fields,
        )
        with _write_lock:
            append_jsonl(config.selector_output, projected)
            done.add(query)
        written += 1
        logger.info(
            "Wrote selector [%d] query=%r pos_score=%.4f neg=%d",
            written,
            preview_text(query),
            float(projected["pos_scores"][0]),
            len(projected["neg"]),
        )

    logger.info("=== Stage: complete ===")
    logger.info(
        "Summary synthesis_ok=%d failures=%d filtered_kept=%d selector_written=%d",
        len(synthesized),
        failures,
        len(kept),
        written,
    )
    logger.info("Gain signals: %s", config.gain_output)
    logger.info("Selector train: %s", config.selector_output)

    if written == 0:
        logger.error("No selector training rows written")
        return 1
    if failures > 0 or dropped:
        logger.warning("Completed with some synthesis/filter drops")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file")
    parser.add_argument(
        "--include-extra-fields",
        action="store_true",
        help="Include provenance fields in selector JSONL",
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
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
