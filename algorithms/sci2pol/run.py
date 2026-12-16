#!/usr/bin/env python3
"""Sci2Pol-Corpus: science–policy brief data curation / synthesis (minimal quick run)."""

from __future__ import annotations

import argparse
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

from lib.config import Sci2PolConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.filter_judge import (  # noqa: E402
    build_coarse_prompt,
    build_fine_prompt,
    coarse_pass,
    fine_pass,
)
from lib.io_utils import (  # noqa: E402
    append_jsonl,
    load_candidates,
    load_done_corpus_ids,
    load_expert_refs,
    load_text_prompt,
)
from lib.length_adjust import adjust_pair_length  # noqa: E402
from lib.parse import parse_judge_response, validate_polished_brief  # noqa: E402
from lib.polish import build_completion_prompt, build_polish_prompt  # noqa: E402
from lib.retrieve import filter_candidates  # noqa: E402

logger = logging.getLogger(__name__)
_log_lock = threading.Lock()
_write_lock = threading.Lock()

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
FILE_LOG_LEVEL = "DEBUG"
SEED_PREVIEW_MAX_LEN = 80
DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_REASONING_EFFORTS = frozenset({"low", "medium", "high", "minimal", "none"})

MINIMUM_CORPUS_KEYS = (
    "id",
    "paper_id",
    "paper_text",
    "draft_brief",
    "polished_brief",
    "pair_kind",
)
EXTRA_CORPUS_KEYS = (
    "model",
    "generated_at",
    "coarse_scores",
    "fine_scores",
    "source_candidate_id",
    "policy_id",
    "paper_title",
)


def setup_logging(config: Sci2PolConfig) -> Path:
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
    config: Sci2PolConfig,
    prompt: str,
    temperature: float,
    max_tokens: int,
    prompt_name: str,
    print_llm_io: bool,
) -> str:
    log_llm_io("PROMPT", prompt_name, prompt, enabled=print_llm_io)
    kwargs: dict[str, Any] = {
        "model": config.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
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


def write_outputs(
    *,
    config: Sci2PolConfig,
    record: dict,
    include_extra_fields: bool,
    done: set[str],
) -> None:
    corpus = project_record(
        record,
        MINIMUM_CORPUS_KEYS,
        EXTRA_CORPUS_KEYS,
        include_extra=include_extra_fields,
    )
    completion = {
        "prompt": build_completion_prompt(record["paper_text"]),
        "completion": record["polished_brief"],
    }
    with _write_lock:
        if record["id"] in done:
            return
        append_jsonl(config.corpus_output, corpus)
        append_jsonl(config.completion_output, completion)
        done.add(record["id"])


def run_coarse_filter(
    candidate: dict,
    *,
    index: int,
    total: int,
    config: Sci2PolConfig,
    client: OpenAI,
    template: str,
    print_llm_io: bool,
) -> dict | None:
    prompt = build_coarse_prompt(
        template,
        paper_abstract=candidate["paper_abstract"],
        policy_document=candidate["policy_text"],
    )
    log_item(
        index,
        total,
        "coarse filter id=%s preview=%r",
        candidate["id"],
        preview_text(candidate["policy_text"]),
    )
    try:
        raw = chat(
            client,
            config=config,
            prompt=prompt,
            temperature=config.filter_temperature,
            max_tokens=config.filter_max_tokens,
            prompt_name=config.prompt_coarse_filter,
            print_llm_io=print_llm_io,
        )
        judged = parse_judge_response(raw, require_doc_similarity=False)
    except Exception as exc:  # noqa: BLE001
        log_item(index, total, "coarse filter error id=%s: %s", candidate["id"], exc)
        return None

    log_item(
        index,
        total,
        "coarse verdict=%s scores=%s id=%s",
        judged["verdict"],
        judged["scores"],
        candidate["id"],
    )
    if not coarse_pass(judged["verdict"]):
        log_item(index, total, "coarse reject id=%s", candidate["id"])
        return None

    enriched = dict(candidate)
    enriched["coarse_scores"] = judged["scores"]
    enriched["coarse_justification"] = judged["justification"]
    return enriched


def run_fine_filter(
    pair: dict,
    *,
    index: int,
    total: int,
    config: Sci2PolConfig,
    client: OpenAI,
    template: str,
    print_llm_io: bool,
) -> dict | None:
    prompt = build_fine_prompt(
        template,
        scientific_article=pair["paper_text"],
        policy_document=pair["draft_brief"],
    )
    log_item(
        index,
        total,
        "fine filter id=%s kind=%s",
        pair["id"],
        pair["pair_kind"],
    )
    try:
        raw = chat(
            client,
            config=config,
            prompt=prompt,
            temperature=config.filter_temperature,
            max_tokens=config.filter_max_tokens,
            prompt_name=config.prompt_fine_filter,
            print_llm_io=print_llm_io,
        )
        judged = parse_judge_response(raw, require_doc_similarity=True)
    except Exception as exc:  # noqa: BLE001
        log_item(index, total, "fine filter error id=%s: %s", pair["id"], exc)
        return None

    doc_sim = int(judged["scores"]["doc_similarity"])
    passed = fine_pass(
        judged["verdict"],
        doc_similarity=doc_sim,
        max_doc_similarity=config.max_doc_similarity,
    )
    log_item(
        index,
        total,
        "fine verdict=%s doc_similarity=%d pass=%s id=%s",
        judged["verdict"],
        doc_sim,
        passed,
        pair["id"],
    )
    if not passed:
        return None

    enriched = dict(pair)
    enriched["fine_scores"] = judged["scores"]
    enriched["fine_justification"] = judged["justification"]
    return enriched


def run_polish(
    pair: dict,
    *,
    index: int,
    total: int,
    config: Sci2PolConfig,
    client: OpenAI,
    template: str,
    expert_refs: list[dict],
    print_llm_io: bool,
) -> dict | None:
    prompt = build_polish_prompt(
        template,
        expert_refs=expert_refs,
        target_paper=pair["paper_text"],
        draft_brief=pair["draft_brief"],
    )
    log_item(index, total, "polish id=%s", pair["id"])
    try:
        raw = chat(
            client,
            config=config,
            prompt=prompt,
            temperature=config.polish_temperature,
            max_tokens=config.polish_max_tokens,
            prompt_name=config.prompt_in_context_polish,
            print_llm_io=print_llm_io,
        )
    except Exception as exc:  # noqa: BLE001
        log_item(index, total, "polish LLM error id=%s: %s", pair["id"], exc)
        return None

    polished = validate_polished_brief(raw)
    if polished is None:
        log_item(index, total, "polish parse fail id=%s", pair["id"])
        return None

    now = datetime.now(timezone.utc).isoformat()
    return {
        **pair,
        "polished_brief": polished,
        "model": config.model,
        "generated_at": now,
    }


def run_pipeline(
    config: Sci2PolConfig,
    *,
    include_extra_fields: bool,
    print_llm_io: bool,
) -> int:
    config = bind_run_output_dir(config)
    file_log_path = setup_logging(config)
    logger.info("Run directory: %s", config.output_dir)
    logger.info("Run log file: %s", file_log_path)

    logger.info("=== Stage 1: load fixtures ===")
    candidates = load_candidates(config.candidates)
    expert_refs = load_expert_refs(config.expert_refs, expected=3)
    logger.info("Loaded %d candidates from %s", len(candidates), config.candidates)
    logger.info("Loaded %d expert refs from %s", len(expert_refs), config.expert_refs)
    for i, cand in enumerate(candidates, start=1):
        logger.info(
            "Candidate [%d/%d] id=%s cites=%d pages=%d abstract_len=%d preview=%r",
            i,
            len(candidates),
            cand["id"],
            cand["cited_paper_count"],
            cand["policy_page_count"],
            len(cand["paper_abstract"]),
            preview_text(cand["policy_text"]),
        )

    logger.info("=== Stage 2: candidate retrieval heuristic ===")
    kept, stats = filter_candidates(candidates, max_citations=config.max_citations)
    logger.info(
        "heuristic kept=%d dropped_citations=%d dropped_no_abstract=%d (max_citations=%d)",
        stats.kept,
        stats.dropped_citations,
        stats.dropped_no_abstract,
        config.max_citations,
    )
    if not kept:
        logger.error("No candidates survived retrieval heuristic")
        return 1

    client = make_client()
    coarse_template = load_text_prompt(config.prompt_coarse_filter_path)
    fine_template = load_text_prompt(config.prompt_fine_filter_path)
    polish_template = load_text_prompt(config.prompt_in_context_polish_path)

    logger.info("=== Stage 3: coarse-grained filtering ===")
    coarse_pass_records: list[dict] = []
    coarse_fail = 0

    def _coarse_one(idx: int, cand: dict) -> dict | None:
        return run_coarse_filter(
            cand,
            index=idx,
            total=len(kept),
            config=config,
            client=client,
            template=coarse_template,
            print_llm_io=print_llm_io,
        )

    if config.workers == 1 or len(kept) == 1:
        for idx, cand in enumerate(kept, start=1):
            result = _coarse_one(idx, cand)
            if result is None:
                coarse_fail += 1
            else:
                coarse_pass_records.append(result)
    else:
        with ThreadPoolExecutor(max_workers=config.workers) as executor:
            futures = {
                executor.submit(_coarse_one, idx, cand): cand["id"]
                for idx, cand in enumerate(kept, start=1)
            }
            for future in as_completed(futures):
                result = future.result()
                if result is None:
                    coarse_fail += 1
                else:
                    coarse_pass_records.append(result)

    logger.info(
        "coarse pass=%d fail=%d",
        len(coarse_pass_records),
        coarse_fail,
    )
    if not coarse_pass_records:
        logger.error("No candidates passed coarse filtering")
        return 1

    logger.info("=== Stage 4: length / summary adjustment ===")
    adjusted: list[dict] = []
    discarded_long = 0
    for cand in coarse_pass_records:
        pairs = adjust_pair_length(cand, max_policy_pages=config.max_policy_pages)
        if not pairs:
            discarded_long += 1
            logger.info(
                "discard long policy without summary id=%s pages=%d",
                cand["id"],
                cand["policy_page_count"],
            )
            continue
        for pair in pairs:
            logger.info(
                "adjusted pair id=%s kind=%s from=%s",
                pair["id"],
                pair["pair_kind"],
                pair["source_candidate_id"],
            )
            adjusted.append(pair)
    logger.info(
        "adjusted_pairs=%d discarded_long_no_summary=%d",
        len(adjusted),
        discarded_long,
    )
    if not adjusted:
        logger.error("No pairs after length adjustment")
        return 1

    logger.info("=== Stage 5: fine-grained filtering ===")
    fine_pass_records: list[dict] = []
    fine_fail = 0

    def _fine_one(idx: int, pair: dict) -> dict | None:
        return run_fine_filter(
            pair,
            index=idx,
            total=len(adjusted),
            config=config,
            client=client,
            template=fine_template,
            print_llm_io=print_llm_io,
        )

    if config.workers == 1 or len(adjusted) == 1:
        for idx, pair in enumerate(adjusted, start=1):
            result = _fine_one(idx, pair)
            if result is None:
                fine_fail += 1
            else:
                fine_pass_records.append(result)
    else:
        with ThreadPoolExecutor(max_workers=config.workers) as executor:
            futures = {
                executor.submit(_fine_one, idx, pair): pair["id"]
                for idx, pair in enumerate(adjusted, start=1)
            }
            for future in as_completed(futures):
                result = future.result()
                if result is None:
                    fine_fail += 1
                else:
                    fine_pass_records.append(result)

    logger.info("fine pass=%d fail=%d", len(fine_pass_records), fine_fail)
    if not fine_pass_records:
        logger.error("No pairs passed fine filtering")
        return 1

    done = load_done_corpus_ids(config.corpus_output)
    logger.info("Existing corpus ids: %d", len(done))

    logger.info("=== Stage 6: in-context polishing ===")
    total_success = 0
    total_failure = 0

    def _polish_one(idx: int, pair: dict) -> dict | None:
        if pair["id"] in done:
            log_item(idx, len(fine_pass_records), "skip existing id=%s", pair["id"])
            return {"__skipped__": True, "id": pair["id"]}
        return run_polish(
            pair,
            index=idx,
            total=len(fine_pass_records),
            config=config,
            client=client,
            template=polish_template,
            expert_refs=expert_refs,
            print_llm_io=print_llm_io,
        )

    polished_results: list[dict | None] = []
    if config.workers == 1 or len(fine_pass_records) == 1:
        for idx, pair in enumerate(fine_pass_records, start=1):
            polished_results.append(_polish_one(idx, pair))
    else:
        with ThreadPoolExecutor(max_workers=config.workers) as executor:
            futures = [
                executor.submit(_polish_one, idx, pair)
                for idx, pair in enumerate(fine_pass_records, start=1)
            ]
            for future in as_completed(futures):
                polished_results.append(future.result())

    logger.info("=== Stage 7: write outputs ===")
    for result in polished_results:
        if result is None:
            total_failure += 1
            continue
        if result.get("__skipped__"):
            continue
        write_outputs(
            config=config,
            record=result,
            include_extra_fields=include_extra_fields,
            done=done,
        )
        total_success += 1
        logger.info("wrote corpus id=%s kind=%s", result["id"], result["pair_kind"])

    logger.info(
        "corpus_written=%d failures=%d corpus=%s completion=%s",
        total_success,
        total_failure,
        config.corpus_output,
        config.completion_output,
    )

    if total_success == 0 and total_failure > 0:
        logger.error("All polish attempts failed; no new output")
        return 1
    if total_failure > 0:
        logger.warning("Completed with some failures")
        return 1
    if total_success == 0 and len(done) > 0:
        logger.info("No new corpus rows; prior output retained")
        return 0
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file")
    parser.add_argument(
        "--include-extra-fields",
        action="store_true",
        help="Include provenance fields in corpus JSONL",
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
