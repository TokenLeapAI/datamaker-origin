#!/usr/bin/env python3
"""Common Corpus: ethical open pre-training data curation (minimal quick run)."""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.config import CommonCorpusConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.dedup import deduplicate  # noqa: E402
from lib.filters import apply_collection_filters  # noqa: E402
from lib.io_utils import (  # noqa: E402
    fill_prompt_template,
    load_seeds_jsonl,
    load_text_prompt,
    preview_text,
    write_jsonl,
)
from lib.ocr_quality import label_ocr_error_tokens, needs_ocr_correction  # noqa: E402
from lib.parse import (  # noqa: E402
    body_text_from_segments,
    parse_ocr_correction,
    parse_segments,
    parse_toxicity,
    toxicity_exceeds,
)
from lib.pii import replace_pii  # noqa: E402
from lib.rights import verify_rights  # noqa: E402

logger = logging.getLogger(__name__)

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
FILE_LOG_LEVEL = "DEBUG"
DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_REASONING_EFFORTS = frozenset({"low", "medium", "high", "minimal", "none"})

MINIMUM_CURATED_KEYS = ("id", "text", "collection", "license", "language")
EXTRA_CURATED_KEYS = (
    "model",
    "generated_at",
    "source_url",
    "ocr_quality",
    "ocr_error_token_count",
    "ocr_error_rate",
    "pii_replacements",
    "toxicity_scores",
    "rights_status",
    "dedup_key",
    "segments",
)


def setup_logging(config: CommonCorpusConfig) -> Path:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    file_log_path = config.run_log
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, LOG_LEVEL.upper()))
    console_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root.addHandler(console_handler)

    file_handler = logging.FileHandler(file_log_path, mode="w", encoding="utf-8")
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


def chat(
    client: OpenAI,
    *,
    prompt: str,
    prompt_name: str,
    config: CommonCorpusConfig,
    temperature: float,
    max_tokens: int,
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


def reject(doc: dict, stage: str, reason: str) -> dict:
    return {"id": doc.get("id", "?"), "stage": stage, "reason": reason}


def run_pipeline(
    config: CommonCorpusConfig,
    *,
    print_llm_io: bool,
    include_extra_fields: bool,
) -> int:
    file_log_path = setup_logging(config)
    logger.info("Run log file: %s", file_log_path)
    logger.info(
        "model=%s workers=%d ocr_threshold=%.2f toxicity_max=%d digit_density=%.2f",
        config.model,
        config.workers,
        config.ocr_quality_threshold,
        config.toxicity_max_severity,
        config.digit_density_threshold,
    )
    if print_llm_io:
        logger.info("--print-llm-io enabled: full LLM prompts/responses will be logged")

    seed = config.random_seed
    if seed is None:
        seed = random.SystemRandom().randint(0, 2**31 - 1)
        logger.info("Generated random_seed=%d", seed)
    else:
        logger.info("Using random_seed=%d", seed)
    random.seed(seed)

    # --- Stage 1: load ---
    logger.info("Stage 1: load seeds from %s", config.seed_data)
    seeds = load_seeds_jsonl(config.seed_data)
    logger.info("Loaded %d seed documents", len(seeds))
    for i, doc in enumerate(seeds, start=1):
        logger.info(
            "Seed [%d/%d] id=%s collection=%s license=%s preview=%r",
            i,
            len(seeds),
            doc["id"],
            doc["collection"],
            doc["license"],
            preview_text(doc["text"]),
        )

    rejects: list[dict] = []
    working: list[dict] = []

    # --- Stage 2: rights ---
    logger.info("Stage 2: rights / license verification")
    for doc in seeds:
        ok, reason = verify_rights(doc)
        if not ok:
            item = reject(doc, "rights", reason)
            rejects.append(item)
            logger.info("REJECT id=%s stage=rights reason=%s", doc["id"], reason)
            continue
        updated = dict(doc)
        updated["rights_status"] = reason
        working.append(updated)
        logger.info("KEEP id=%s stage=rights status=%s", doc["id"], reason)
    logger.info("After rights: kept=%d rejected=%d", len(working), len(rejects))

    # --- Stage 3: collection filters ---
    logger.info("Stage 3: collection filters")
    filtered: list[dict] = []
    for doc in working:
        ok, reason, updated = apply_collection_filters(
            doc, digit_density_threshold=config.digit_density_threshold
        )
        if not ok:
            item = reject(updated, "collection_filter", reason)
            rejects.append(item)
            logger.info("REJECT id=%s stage=collection_filter reason=%s", updated["id"], reason)
            continue
        filtered.append(updated)
        logger.info("KEEP id=%s stage=collection_filter reason=%s", updated["id"], reason)
    working = filtered
    logger.info("After collection filters: kept=%d", len(working))

    client = make_client()
    ocr_prompt_t = load_text_prompt(config.prompt_ocr_correct_path)
    seg_prompt_t = load_text_prompt(config.prompt_segment_path)
    tox_prompt_t = load_text_prompt(config.prompt_toxicity_path)

    # --- Stage 4+5: OCR triage (OCRoscope + OCRerrcr stand-ins) + correction ---
    logger.info("Stage 4/5: OCR quality triage + correction")
    ocr_docs: list[dict] = []
    for doc in working:
        quality, needs = needs_ocr_correction(
            doc["text"], threshold=config.ocr_quality_threshold
        )
        token_labels = label_ocr_error_tokens(doc["text"])
        error_tokens = [lab for lab in token_labels if lab["is_error"]]
        error_rate = (
            round(len(error_tokens) / len(token_labels), 4) if token_labels else 0.0
        )
        updated = dict(doc)
        updated["ocr_quality"] = quality
        updated["needs_ocr_correction"] = needs
        updated["ocr_error_tokens"] = error_tokens
        updated["ocr_error_token_count"] = len(error_tokens)
        updated["ocr_error_rate"] = error_rate
        logger.info(
            "OCR triage id=%s quality=%.4f error_tokens=%d error_rate=%.4f needs_correction=%s",
            doc["id"],
            quality,
            len(error_tokens),
            error_rate,
            needs,
        )
        if needs:
            prompt = fill_prompt_template(ocr_prompt_t, text=doc["text"])
            try:
                raw = chat(
                    client,
                    prompt=prompt,
                    prompt_name="ocr_correct",
                    config=config,
                    temperature=config.ocr_temperature,
                    max_tokens=config.ocr_max_tokens,
                    print_llm_io=print_llm_io,
                )
                corrected = parse_ocr_correction(raw)
                if corrected is None:
                    logger.warning(
                        "OCR correction parse failed id=%s; keeping original text",
                        doc["id"],
                    )
                    updated["ocr_correction_status"] = "parse_failed_kept_original"
                else:
                    updated["text_before_ocr"] = doc["text"]
                    updated["text"] = corrected
                    updated["ocr_correction_status"] = "corrected"
                    logger.info(
                        "OCR corrected id=%s preview=%r",
                        doc["id"],
                        preview_text(corrected),
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "OCR correction LLM failed id=%s err=%s; keeping original",
                    doc["id"],
                    exc,
                )
                updated["ocr_correction_status"] = f"llm_failed_kept_original:{exc}"
        else:
            updated["ocr_correction_status"] = "skipped_high_quality"
        ocr_docs.append(updated)
    working = ocr_docs

    # --- Stage 6: segmentation ---
    logger.info("Stage 6: text segmentation")
    seg_docs: list[dict] = []
    for doc in working:
        prompt = fill_prompt_template(seg_prompt_t, text=doc["text"])
        updated = dict(doc)
        try:
            raw = chat(
                client,
                prompt=prompt,
                prompt_name="segment",
                config=config,
                temperature=config.segment_temperature,
                max_tokens=config.segment_max_tokens,
                print_llm_io=print_llm_io,
            )
            segments = parse_segments(raw)
            if segments is None:
                logger.warning(
                    "Segmentation parse failed id=%s; using full text as one segment",
                    doc["id"],
                )
                segments = [{"label": "text", "text": doc["text"]}]
                updated["segment_status"] = "parse_failed_fallback"
            else:
                updated["segment_status"] = "ok"
            updated["segments"] = segments
            updated["text"] = body_text_from_segments(segments, doc["text"])
            logger.info(
                "Segmented id=%s n_segments=%d labels=%s",
                doc["id"],
                len(segments),
                [s["label"] for s in segments],
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Segmentation LLM failed id=%s err=%s; keeping text",
                doc["id"],
                exc,
            )
            updated["segments"] = [{"label": "text", "text": doc["text"]}]
            updated["segment_status"] = f"llm_failed:{exc}"
        seg_docs.append(updated)
    working = seg_docs

    # --- Stage 7: PII ---
    logger.info("Stage 7: PII replacement")
    pii_docs: list[dict] = []
    for doc in working:
        result = replace_pii(doc["text"])
        updated = dict(doc)
        updated["text"] = result.text
        updated["pii_replacements"] = result.replacements
        updated["pii_by_type"] = result.by_type
        logger.info(
            "PII id=%s replacements=%d by_type=%s",
            doc["id"],
            result.replacements,
            result.by_type,
        )
        pii_docs.append(updated)
    working = pii_docs

    # --- Stage 8: toxicity ---
    logger.info("Stage 8: toxicity filter")
    tox_docs: list[dict] = []
    for doc in working:
        prompt = fill_prompt_template(tox_prompt_t, text=doc["text"])
        updated = dict(doc)
        try:
            raw = chat(
                client,
                prompt=prompt,
                prompt_name="toxicity",
                config=config,
                temperature=config.toxicity_temperature,
                max_tokens=config.toxicity_max_tokens,
                print_llm_io=print_llm_io,
            )
            scores = parse_toxicity(raw)
            if scores is None:
                logger.warning(
                    "Toxicity parse failed id=%s; keeping with warning (stand-in policy)",
                    doc["id"],
                )
                updated["toxicity_scores"] = None
                updated["toxicity_status"] = "parse_failed_kept"
                tox_docs.append(updated)
                continue
            updated["toxicity_scores"] = scores
            exceeded = toxicity_exceeds(
                scores, max_severity=config.toxicity_max_severity
            )
            if exceeded:
                reason = f"toxicity_exceeded:{','.join(f'{d}={scores[d]}' for d in exceeded)}"
                rejects.append(reject(doc, "toxicity", reason))
                logger.info("REJECT id=%s stage=toxicity reason=%s", doc["id"], reason)
                continue
            updated["toxicity_status"] = "passed"
            logger.info("KEEP id=%s stage=toxicity scores=%s", doc["id"], scores)
            tox_docs.append(updated)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Toxicity LLM failed id=%s err=%s; keeping with warning",
                doc["id"],
                exc,
            )
            updated["toxicity_scores"] = None
            updated["toxicity_status"] = f"llm_failed_kept:{exc}"
            tox_docs.append(updated)
    working = tox_docs
    logger.info("After toxicity: kept=%d", len(working))

    # --- Stage 9: dedup ---
    logger.info("Stage 9: deduplication")
    kept, dup_rejects = deduplicate(working)
    for item in dup_rejects:
        rejects.append(item)
        logger.info(
            "REJECT id=%s stage=dedup reason=%s",
            item["id"],
            item["reason"],
        )
    working = kept
    logger.info("After dedup: kept=%d duplicates=%d", len(working), len(dup_rejects))

    # --- Stage 10: emit ---
    logger.info("Stage 10: emit curated corpus")
    generated_at = datetime.now(timezone.utc).isoformat()
    curated_records: list[dict] = []
    for doc in working:
        record = dict(doc)
        record["model"] = config.model
        record["generated_at"] = generated_at
        curated_records.append(
            project_record(
                record,
                MINIMUM_CURATED_KEYS,
                EXTRA_CURATED_KEYS,
                include_extra=include_extra_fields,
            )
        )

    write_jsonl(config.curated_output, curated_records)
    write_jsonl(config.rejects_output, rejects)
    # Also persist a stage snapshot for debugging.
    intermediate_path = config.output_dir / "intermediate_kept.jsonl"
    write_jsonl(intermediate_path, working)

    logger.info("Wrote %d curated docs -> %s", len(curated_records), config.curated_output)
    logger.info("Wrote %d rejects -> %s", len(rejects), config.rejects_output)
    logger.info("Wrote intermediate snapshot -> %s", intermediate_path)

    if not curated_records:
        logger.error("No curated documents produced")
        return 1
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Common Corpus ethical pre-training data curation (minimal quick run)"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_PROJECT_DIR / "io_data/config/quick.yaml",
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
        help="Include provenance fields in curated.jsonl",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config.resolve())
    config = bind_run_output_dir(config)
    return run_pipeline(
        config,
        print_llm_io=args.print_llm_io,
        include_extra_fields=args.include_extra_fields,
    )


if __name__ == "__main__":
    raise SystemExit(main())
