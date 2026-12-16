#!/usr/bin/env python3
"""WebR: instruction-tuning data synthesis via web reconstruction (minimal quick run)."""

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

from lib.config import PipelineConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.filter import filter_special_pattern  # noqa: E402
from lib.format_pairs import format_it_record, merge_wi_wr  # noqa: E402
from lib.io_utils import (  # noqa: E402
    append_jsonl,
    fill_prompt_template,
    load_done_prompt_ids,
    load_text_prompt,
    load_web_docs_jsonl,
)
from lib.minhash_dedup import self_minhash_rm  # noqa: E402
from lib.section import (  # noqa: E402
    assign_categories,
    choose_len_limit,
    choose_request_word,
    is_wi_category,
    is_wr_category,
    section_webpage,
)

logger = logging.getLogger(__name__)
_log_lock = threading.Lock()
_write_lock = threading.Lock()

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
FILE_LOG_LEVEL = "DEBUG"
SEED_PREVIEW_MAX_LEN = 60
SYSTEM_PROMPT = "You are a helpful assistant."
DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_REASONING_EFFORTS = frozenset({"low", "medium", "high", "minimal", "none"})

MINIMUM_OUTPUT_KEYS = (
    "prompt_id",
    "instruction",
    "response",
    "category",
    "messages",
)
EXTRA_OUTPUT_KEYS = (
    "model",
    "generated_at",
    "author",
    "webpage",
    "webpage_id",
    "rollout_response",
)

CATEGORY_PROMPT_KEYS = {
    "WI_all": "wi_all",
    "WI_part": "wi_part",
    "WR_all": "wr_all",
    "WR_part": "wr_part",
}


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
    include_extra_fields: bool,
) -> dict[str, Any]:
    projected = {key: record[key] for key in MINIMUM_OUTPUT_KEYS if key in record}
    if include_extra_fields:
        for key in EXTRA_OUTPUT_KEYS:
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


def load_templates(config: PipelineConfig) -> dict[str, str]:
    return {
        "author": load_text_prompt(config.prompt_author_path),
        "wi_all": load_text_prompt(config.prompt_wi_all_path),
        "wi_part": load_text_prompt(config.prompt_wi_part_path),
        "wr_all": load_text_prompt(config.prompt_wr_all_path),
        "wr_part": load_text_prompt(config.prompt_wr_part_path),
        "wi_response": load_text_prompt(config.prompt_wi_response_path),
        "wr_refine": load_text_prompt(config.prompt_wr_refine_path),
    }


def synthesize_one(
    doc: dict[str, Any],
    *,
    index: int,
    total: int,
    category: str,
    config: PipelineConfig,
    client: OpenAI,
    templates: dict[str, str],
    rng: random.Random,
    print_llm_io: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    """Run author → section → request → response/refine for one document."""
    doc_id = doc["id"]
    webpage_full = doc["webpage"]
    log_item(index, total, "start id=%s category=%s", doc_id, category)

    # Stage: author
    author_prompt = fill_prompt_template(templates["author"], web=webpage_full)
    try:
        author = chat(
            client,
            config=config,
            prompt=author_prompt,
            prompt_name="author",
            print_llm_io=print_llm_io,
        ).strip()
    except Exception as exc:  # noqa: BLE001
        log_item(index, total, "author LLM error: %s", exc)
        return None, f"author_llm_error:{exc}"
    if not author:
        log_item(index, total, "author empty")
        return None, "author_empty"
    log_item(index, total, "author=%r", preview_text(author))

    # Stage: section truncation
    webpage = section_webpage(
        webpage_full,
        sample_method=config.section_method,
        rng=rng,
    )
    log_item(
        index,
        total,
        "sectioned webpage chars=%d→%d",
        len(webpage_full),
        len(webpage),
    )

    # Stage: request
    prompt_key = CATEGORY_PROMPT_KEYS[category]
    word = choose_request_word(category, rng)
    len_limit = choose_len_limit(rng)
    request_prompt = fill_prompt_template(
        templates[prompt_key],
        web=webpage,
        author=author,
        word=word,
        len_limit=str(len_limit),
    )
    try:
        request = chat(
            client,
            config=config,
            prompt=request_prompt,
            prompt_name=prompt_key,
            print_llm_io=print_llm_io,
        ).strip()
    except Exception as exc:  # noqa: BLE001
        log_item(index, total, "request LLM error: %s", exc)
        return None, f"request_llm_error:{exc}"
    if not request:
        log_item(index, total, "request empty")
        return None, "request_empty"
    log_item(index, total, "request=%r", preview_text(request))

    now = datetime.now(timezone.utc).isoformat()
    record: dict[str, Any] = {
        "id": doc_id,
        "domain": doc.get("domain"),
        "webpage_full": webpage_full,
        "webpage": webpage,
        "author": author,
        "category": category,
        "request": request,
        "model": config.model,
        "generated_at": now,
    }

    # Stage: response
    if is_wi_category(category):
        wi_prompt = fill_prompt_template(
            templates["wi_response"],
            web=webpage,
            request=request,
        )
        try:
            response = chat(
                client,
                config=config,
                prompt=wi_prompt,
                prompt_name="wi_response",
                print_llm_io=print_llm_io,
            ).strip()
        except Exception as exc:  # noqa: BLE001
            log_item(index, total, "wi response LLM error: %s", exc)
            return None, f"wi_response_llm_error:{exc}"
        if not response:
            log_item(index, total, "wi response empty")
            return None, "wi_response_empty"
        record["response"] = response
        log_item(index, total, "wi response ok chars=%d", len(response))
        return record, None

    # WR: rollout then refine
    try:
        rollout = chat(
            client,
            config=config,
            prompt=request,
            prompt_name="wr_rollout",
            print_llm_io=print_llm_io,
        ).strip()
    except Exception as exc:  # noqa: BLE001
        log_item(index, total, "wr rollout LLM error: %s", exc)
        return None, f"wr_rollout_llm_error:{exc}"
    if not rollout:
        log_item(index, total, "wr rollout empty")
        return None, "wr_rollout_empty"
    record["rollout_response"] = rollout
    log_item(index, total, "wr rollout ok chars=%d", len(rollout))

    refine_prompt = fill_prompt_template(
        templates["wr_refine"],
        web=webpage,
        request=request,
        answer=rollout,
    )
    try:
        refined = chat(
            client,
            config=config,
            prompt=refine_prompt,
            prompt_name="wr_refine",
            print_llm_io=print_llm_io,
        ).strip()
    except Exception as exc:  # noqa: BLE001
        log_item(index, total, "wr refine LLM error: %s", exc)
        return None, f"wr_refine_llm_error:{exc}"
    if not refined:
        log_item(index, total, "wr refine empty")
        return None, "wr_refine_empty"
    record["response"] = refined
    log_item(index, total, "wr refine ok chars=%d", len(refined))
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

    logger.info("=== Stage: load web documents ===")
    docs = load_web_docs_jsonl(config.web_docs)
    logger.info("Loaded %d web documents from %s", len(docs), config.web_docs)
    for i, doc in enumerate(docs, start=1):
        logger.info(
            "Doc [%d/%d] id=%s domain=%s preview=%r",
            i,
            len(docs),
            doc["id"],
            doc.get("domain"),
            preview_text(doc["webpage"]),
        )

    if config.random_seed is None:
        resolved_seed = random.SystemRandom().randint(0, 2**31 - 1)
        logger.info("RNG seed (auto-generated): %d", resolved_seed)
    else:
        resolved_seed = config.random_seed
        logger.info("RNG seed: %d", resolved_seed)
    rng = random.Random(resolved_seed)

    categories = assign_categories(len(docs))
    logger.info("=== Stage: assign categories ===")
    for i, (doc, cat) in enumerate(zip(docs, categories), start=1):
        logger.info("[%d/%d] id=%s → %s", i, len(docs), doc["id"], cat)

    templates = load_templates(config)
    client = make_client()

    logger.info("=== Stage: synthesize (author → request → response) ===")
    synthesized: list[dict[str, Any]] = []
    failures = 0
    pending = list(enumerate(docs))

    def _worker(
        idx: int,
        doc: dict[str, Any],
        worker_rng: random.Random,
    ) -> tuple[int, dict[str, Any] | None, str | None]:
        record, reason = synthesize_one(
            doc,
            index=idx + 1,
            total=len(docs),
            category=categories[idx],
            config=config,
            client=client,
            templates=templates,
            rng=worker_rng,
            print_llm_io=print_llm_io,
        )
        return idx, record, reason

    results: list[tuple[int, dict[str, Any] | None, str | None]] = []
    if config.workers == 1 or len(pending) == 1:
        for idx, doc in pending:
            worker_rng = random.Random(rng.random())
            results.append(_worker(idx, doc, worker_rng))
    else:
        with ThreadPoolExecutor(max_workers=config.workers) as executor:
            futures = []
            for idx, doc in pending:
                worker_rng = random.Random(rng.random())
                futures.append(executor.submit(_worker, idx, doc, worker_rng))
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

    logger.info("=== Stage: quality filter ===")
    filtered, filter_deleted = filter_special_pattern(synthesized)
    logger.info(
        "Filter: kept=%d deleted=%d",
        len(filtered),
        filter_deleted,
    )

    wi_pool = [d for d in filtered if is_wi_category(str(d.get("category", "")))]
    wr_pool = [d for d in filtered if is_wr_category(str(d.get("category", "")))]
    logger.info("Pools before MinHash: WI=%d WR=%d", len(wi_pool), len(wr_pool))

    logger.info("=== Stage: MinHash dedup ===")
    wi_dedup, wi_removed = self_minhash_rm(
        wi_pool,
        threshold=config.minhash_threshold,
        num_perm=config.minhash_num_perm,
    )
    wr_dedup, wr_removed = self_minhash_rm(
        wr_pool,
        threshold=config.minhash_threshold,
        num_perm=config.minhash_num_perm,
    )
    logger.info(
        "MinHash: WI %d→%d (removed %d); WR %d→%d (removed %d)",
        len(wi_pool),
        len(wi_dedup),
        wi_removed,
        len(wr_pool),
        len(wr_dedup),
        wr_removed,
    )

    logger.info("=== Stage: merge WI/WR and format IT pairs ===")
    merged = merge_wi_wr(
        wi_dedup,
        wr_dedup,
        save_num=config.save_num,
        rng=rng,
    )
    logger.info("Merged candidates: %d (save_num=%d)", len(merged), config.save_num)

    done = load_done_prompt_ids(config.it_output)
    written = 0
    by_category: dict[str, int] = {}
    for i, doc in enumerate(merged):
        formatted = format_it_record(doc, index=i, rng=rng)
        if formatted["prompt_id"] in done:
            logger.info("Skip existing prompt_id=%s", formatted["prompt_id"])
            continue
        projected = project_record(
            formatted,
            include_extra_fields=include_extra_fields,
        )
        with _write_lock:
            append_jsonl(config.it_output, projected)
            done.add(formatted["prompt_id"])
        written += 1
        cat = str(formatted.get("category", ""))
        by_category[cat] = by_category.get(cat, 0) + 1
        logger.info(
            "Wrote [%d] prompt_id=%s category=%s instruction=%r",
            written,
            formatted["prompt_id"],
            cat,
            preview_text(formatted["instruction"]),
        )

    logger.info("=== Stage: complete ===")
    logger.info(
        "Wrote %d IT pairs to %s (by category: %s)",
        written,
        config.it_output,
        by_category,
    )
    logger.info(
        "Summary failures=%d filter_deleted=%d minhash_removed=%d",
        failures,
        filter_deleted,
        wi_removed + wr_removed,
    )

    if written == 0:
        logger.error("No IT pairs written")
        return 1
    if failures > 0 or filter_deleted > 0:
        logger.warning("Completed with some synthesis/filter failures")
        return 1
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
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
