#!/usr/bin/env python3
"""MedVLSynther: medical VQA data curation / synthesis (minimal quick run)."""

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

from lib.config import MedVLConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.decontam import decontaminate  # noqa: E402
from lib.filter_labels import filter_figures  # noqa: E402
from lib.generate import build_generate_messages, build_generate_prompt  # noqa: E402
from lib.io_utils import (  # noqa: E402
    append_jsonl,
    load_done_ids,
    load_eval_stems,
    load_figures_jsonl,
    load_text_prompt,
)
from lib.parse import extract_json_object, validate_mcq, validate_rubric_payload  # noqa: E402
from lib.rebalance import rebalance_records  # noqa: E402
from lib.rubric import annotate_record  # noqa: E402
from lib.verify import build_verify_messages, build_verify_prompt  # noqa: E402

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

MINIMUM_VQA_KEYS = (
    "id",
    "question",
    "options",
    "answer",
    "image_paths",
    "caption",
    "context",
    "verify_pass",
    "verify_score",
)
EXTRA_VQA_KEYS = (
    "model",
    "generated_at",
    "rubric_verification",
    "verify_fail_reasons",
    "answer_remap",
    "image_primary_label",
    "image_secondary_label",
)
MINIMUM_COMPLETION_KEYS = ("prompt", "completion")


def setup_logging(config: MedVLConfig) -> Path:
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
    projected = {key: record[key] for key in keys if key in record}
    if include_extra:
        for key in extra:
            if key in record:
                projected[key] = record[key]
    return projected


def call_llm(
    client: OpenAI,
    messages: list[dict[str, Any]],
    *,
    config: MedVLConfig,
    temperature: float,
    max_tokens: int,
    prompt_name: str,
    print_llm_io: bool,
) -> str:
    prompt_preview = ""
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            prompt_preview += content
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    prompt_preview += str(part.get("text", ""))
                elif isinstance(part, dict) and part.get("type") == "image_url":
                    prompt_preview += "\n[IMAGE_ATTACHED]\n"
    log_llm_io("PROMPT", prompt_name, prompt_preview, enabled=print_llm_io)

    kwargs: dict[str, Any] = {
        "model": config.model,
        "messages": messages,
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


def synthesize_one(
    index: int,
    total: int,
    record: dict[str, Any],
    *,
    client: OpenAI,
    config: MedVLConfig,
    gen_template: str,
    ver_template: str,
    print_llm_io: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    fig_id = record["id"]
    log_item(index, total, "generate start id=%s caption=%s", fig_id, preview_text(record["caption"][0]))
    try:
        gen_prompt = build_generate_prompt(gen_template, record)
        gen_messages = build_generate_messages(
            gen_prompt,
            record,
            project_dir=_PROJECT_DIR,
            figures_path=config.figures,
            ignore_image=config.ignore_image,
        )
        gen_text = call_llm(
            client,
            gen_messages,
            config=config,
            temperature=config.generate_temperature,
            max_tokens=config.generate_max_tokens,
            prompt_name="generate_mcq",
            print_llm_io=print_llm_io,
        )
        mcq, mcq_err = validate_mcq(extract_json_object(gen_text))
        if mcq_err or mcq is None:
            log_item(index, total, "generate parse fail id=%s err=%s", fig_id, mcq_err)
            return None, f"generate_parse:{mcq_err}"

        log_item(index, total, "verify start id=%s answer=%s", fig_id, mcq["answer"])
        ver_prompt = build_verify_prompt(ver_template, record, mcq)
        ver_messages = build_verify_messages(
            ver_prompt,
            record,
            project_dir=_PROJECT_DIR,
            figures_path=config.figures,
            ignore_image=config.ignore_image,
        )
        ver_text = call_llm(
            client,
            ver_messages,
            config=config,
            temperature=config.verify_temperature,
            max_tokens=config.verify_max_tokens,
            prompt_name="verify_mcq",
            print_llm_io=print_llm_io,
        )
        rubric_payload, rub_err = validate_rubric_payload(extract_json_object(ver_text))
        if rub_err or rubric_payload is None:
            log_item(index, total, "verify parse fail id=%s err=%s", fig_id, rub_err)
            return None, f"verify_parse:{rub_err}"

        now = datetime.now(timezone.utc).isoformat()
        out = {
            "id": fig_id,
            "caption": record["caption"],
            "context": record["context"],
            "image_paths": record.get("image_paths", []),
            "image_primary_label": record.get("image_primary_label", []),
            "image_secondary_label": record.get("image_secondary_label", []),
            "generated_vqa": mcq,
            "question": mcq["question"],
            "options": mcq["options"],
            "answer": mcq["answer"],
            "rubric_verification": rubric_payload,
            "model": config.model,
            "generated_at": now,
            "_completion_prompt": (
                f"Image(s): {record.get('image_paths')}\n"
                f"Caption: {record['caption']}\n"
                f"Question: {mcq['question']}\n"
                f"Options: {mcq['options']}"
            ),
            "_completion_completion": mcq["answer"],
        }
        annotated = annotate_record(out)
        log_item(
            index,
            total,
            "annotate id=%s pass=%s score=%s",
            fig_id,
            annotated.get("verify_pass"),
            annotated.get("verify_score"),
        )
        return annotated, None
    except Exception as exc:  # noqa: BLE001 — per-item isolation
        logger.exception("synthesize failed id=%s", fig_id)
        return None, f"exception:{exc}"


def passes_threshold(rec: dict[str, Any], *, min_score: float, require_pass: bool) -> bool:
    score = rec.get("verify_score")
    if score is None:
        return False
    if require_pass and rec.get("verify_pass") is not True:
        return False
    try:
        return float(score) >= float(min_score)
    except (TypeError, ValueError):
        return False


def run_pipeline(config: MedVLConfig, *, include_extra: bool, print_llm_io: bool) -> int:
    if config.random_seed is not None:
        random.seed(config.random_seed)

    log_path = setup_logging(config)
    logger.info("MedVLSynther quick run starting")
    logger.info("run_dir=%s", config.output_dir)
    logger.info("log_file=%s", log_path)
    logger.info(
        "model=%s max_samples=%s min_score=%s require_pass=%s ignore_image=%s print_llm_io=%s",
        config.model,
        config.max_samples,
        config.min_score,
        config.require_pass,
        config.ignore_image,
        print_llm_io,
    )

    figures = load_figures_jsonl(config.figures)
    eval_stems = load_eval_stems(config.eval_stems)
    logger.info("stage1 load: figures=%d eval_stems=%d", len(figures), len(eval_stems))

    kept, dropped = filter_figures(figures, max_samples=config.max_samples)
    logger.info(
        "stage1 label filter: kept=%d dropped=%d reasons=%s",
        len(kept),
        len(dropped),
        [d.get("_drop_reason") for d in dropped],
    )
    if not kept:
        logger.error("No figures remaining after label filter")
        return 1

    done_ids = load_done_ids(config.vqa_output)
    pending = [rec for rec in kept if rec["id"] not in done_ids]
    logger.info("resume: already_done=%d pending=%d", len(done_ids), len(pending))
    if not pending:
        logger.info("Nothing pending; outputs already complete")
        return 0

    gen_template = load_text_prompt(config.prompt_generate_mcq_path)
    ver_template = load_text_prompt(config.prompt_verify_mcq_path)
    client = make_client()

    synthesized: list[dict[str, Any]] = []
    failures = 0
    total = len(pending)

    def _work(payload: tuple[int, dict[str, Any]]) -> tuple[dict[str, Any] | None, str | None]:
        idx, rec = payload
        return synthesize_one(
            idx,
            total,
            rec,
            client=client,
            config=config,
            gen_template=gen_template,
            ver_template=ver_template,
            print_llm_io=print_llm_io,
        )

    indexed = list(enumerate(pending, start=1))
    if config.workers == 1:
        results = [_work(item) for item in indexed]
    else:
        results = []
        with ThreadPoolExecutor(max_workers=config.workers) as pool:
            futures = {pool.submit(_work, item): item[0] for item in indexed}
            for fut in as_completed(futures):
                results.append(fut.result())

    for rec, err in results:
        if err or rec is None:
            failures += 1
            continue
        synthesized.append(rec)

    logger.info("stage2-4 synthesize/verify/annotate: ok=%d fail=%d", len(synthesized), failures)

    filtered = [
        rec
        for rec in synthesized
        if passes_threshold(rec, min_score=config.min_score, require_pass=config.require_pass)
    ]
    logger.info(
        "stage5 filter: in=%d kept=%d min_score=%s require_pass=%s",
        len(synthesized),
        len(filtered),
        config.min_score,
        config.require_pass,
    )

    # If essentials are too strict for the flash VLM, fall back to score-only keep
    # so the quick run still exercises rebalance/decontam/emit on generated items.
    working = filtered
    if not working and synthesized:
        logger.warning(
            "No items passed essential+score gate; falling back to score-only (>= %s) for quick-run continuity",
            config.min_score,
        )
        working = [
            rec
            for rec in synthesized
            if passes_threshold(rec, min_score=config.min_score, require_pass=False)
        ]
    if not working and synthesized:
        logger.warning("Score gate empty; keeping all successfully synthesized items for quick-run emit")
        working = list(synthesized)

    rebalanced = rebalance_records(working)
    logger.info("stage6 rebalance: n=%d", len(rebalanced))

    clean, dirty = decontaminate(
        rebalanced,
        eval_stems,
        threshold=config.decontam_overlap,
    )
    logger.info("stage7 decontam: kept=%d dropped=%d", len(clean), len(dirty))
    for item in dirty:
        logger.info(
            "decontam drop id=%s match=%s",
            item.get("id"),
            preview_text(str(item.get("_decontam_match") or "")),
        )

    written = 0
    for rec in clean:
        out_rec = project_record(
            rec,
            MINIMUM_VQA_KEYS,
            EXTRA_VQA_KEYS,
            include_extra=include_extra,
        )
        completion = {
            "prompt": rec.get("_completion_prompt", ""),
            "completion": rec.get("_completion_completion", rec.get("answer", "")),
        }
        with _write_lock:
            append_jsonl(config.vqa_output, out_rec)
            append_jsonl(
                config.completion_output,
                project_record(
                    completion,
                    MINIMUM_COMPLETION_KEYS,
                    (),
                    include_extra=False,
                ),
            )
        written += 1

    logger.info("stage8 emit: medsyn_vqa=%s rows=%d", config.vqa_output, written)
    logger.info("stage8 emit: completion=%s", config.completion_output)

    if written == 0 and failures == total:
        logger.error("All synthesis attempts failed")
        return 1
    if failures:
        logger.warning("Completed with %d item failure(s)", failures)
        return 1
    logger.info("MedVLSynther quick run finished OK")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MedVLSynther medical VQA synthesis (quick run)")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument(
        "--include-extra-fields",
        action="store_true",
        help="Include provenance fields in medsyn_vqa.jsonl",
    )
    parser.add_argument(
        "--print-llm-io",
        action="store_true",
        help="Print full LLM prompts and responses to stdout and the run log (off by default)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_config(Path(args.config).resolve())
        config = bind_run_output_dir(config)
    except Exception as exc:  # noqa: BLE001
        print(f"Config error: {exc}", file=sys.stderr)
        return 1
    try:
        return run_pipeline(
            config,
            include_extra=args.include_extra_fields,
            print_llm_io=args.print_llm_io,
        )
    except Exception as exc:  # noqa: BLE001
        logging.getLogger(__name__).exception("Fatal error")
        print(f"Fatal error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
