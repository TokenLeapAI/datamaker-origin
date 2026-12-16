#!/usr/bin/env python3
"""MGA reformulation: genre-audience augmentation for pretraining text."""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.clean import (  # noqa: E402
    cap_source,
    clean_reformulation,
    find_high_frequency_lines,
    keyword_coverage,
    strip_normalized_lines,
)
from lib.config import MgaConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.genre_audience import parse_genre_audience_pairs  # noqa: E402
from lib.io_utils import append_jsonl, fill_prompt_template, load_documents, load_text_prompt  # noqa: E402
from lib.judge import parse_judgment  # noqa: E402
from lib.reformulate import parse_reformulation  # noqa: E402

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
_THINK = re.compile(r"(?is)<(?:think|thinking|reasoning)>.*?</(?:think|thinking|reasoning)>")
_ATTEMPTS = 2

MINIMUM_CORPUS_KEYS = (
    "id",
    "source_doc_id",
    "source",
    "pair_index",
    "genre",
    "audience",
    "text",
    "consistency_score",
    "keyword_coverage",
)
EXTRA_CORPUS_KEYS = (
    "consistency_analysis",
    "model",
    "generated_at",
    "reformulation_prompt",
)


@dataclass
class Stats:
    pairs: int = 0
    reformulated: int = 0
    kept: int = 0
    rejected_score: int = 0
    rejected_clean: int = 0
    generation_failures: int = 0

    def add(self, other: Stats) -> None:
        for name in (
            "pairs",
            "reformulated",
            "kept",
            "rejected_score",
            "rejected_clean",
            "generation_failures",
        ):
            setattr(self, name, getattr(self, name) + getattr(other, name))


@dataclass
class PairWork:
    pair_index: int
    genre: str
    audience: str


@dataclass
class Kept:
    record: dict
    source_text: str


@dataclass
class DocOutcome:
    index: int
    stats: Stats
    kept: list[Kept]


def setup_logging(config: MgaConfig) -> Path:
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


def preview_text(text: str, *, max_len: int = SEED_PREVIEW_MAX_LEN) -> str:
    stripped = " ".join(text.split())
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


def write_record(path: Path, record: dict) -> None:
    with _write_lock:
        append_jsonl(path, record)


def visible_response(text: str) -> str:
    return _THINK.sub("", text).strip()


def chat(
    client: OpenAI,
    *,
    config: MgaConfig,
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
    raw = ""
    if response.choices:
        message = response.choices[0].message
        raw = (message.content if message is not None else None) or ""
    log_llm_io("RESPONSE", prompt_name, raw, enabled=print_llm_io)
    text = visible_response(raw)
    logger.info("llm %s response_chars=%d", prompt_name, len(text))
    return text


def complete(
    client: OpenAI,
    *,
    config: MgaConfig,
    prompt: str,
    temperature: float,
    max_tokens: int,
    prompt_name: str,
    print_llm_io: bool,
    parse: Callable[[str], Any],
    is_ok: Callable[[Any], bool],
) -> Any | None:
    """Call the model up to two times until ``parse`` returns an accepted value."""
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            raw = chat(
                client,
                config=config,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                prompt_name=prompt_name,
                print_llm_io=print_llm_io,
            )
        except Exception as exc:  # noqa: BLE001 — per-call failure, then one retry
            logger.warning(
                "LLM error prompt=%s attempt=%d/%d: %s",
                prompt_name,
                attempt,
                _ATTEMPTS,
                exc,
            )
            if attempt < _ATTEMPTS:
                time.sleep(2)
            continue
        parsed = parse(raw)
        if is_ok(parsed):
            return parsed
        logger.warning(
            "unparseable prompt=%s attempt=%d/%d preview=%r",
            prompt_name,
            attempt,
            _ATTEMPTS,
            preview_text(raw, max_len=200),
        )
    return None


def corpus_record(
    *,
    doc: dict,
    pair: PairWork,
    text: str,
    score: int,
    analysis: str,
    coverage: float,
    config: MgaConfig,
    include_extra_fields: bool,
) -> dict:
    record = {
        "id": f"{doc['id']}-p{pair.pair_index}",
        "source_doc_id": doc["id"],
        "source": doc["source"],
        "pair_index": pair.pair_index,
        "genre": pair.genre,
        "audience": pair.audience,
        "text": text,
        "consistency_score": score,
        "keyword_coverage": round(coverage, 4),
    }
    if include_extra_fields:
        record["consistency_analysis"] = analysis
        record["model"] = config.model
        record["generated_at"] = datetime.now(timezone.utc).isoformat()
        record["reformulation_prompt"] = config.prompt_reformulate
    return {key: record[key] for key in (*MINIMUM_CORPUS_KEYS, *(EXTRA_CORPUS_KEYS if include_extra_fields else ()))}


def process_document(
    doc: dict,
    *,
    index: int,
    total: int,
    config: MgaConfig,
    client: OpenAI,
    genre_template: str,
    reform_template: str,
    judge_template: str,
    include_extra_fields: bool,
    print_llm_io: bool,
) -> tuple[Stats, list[Kept]]:
    stats = Stats()
    kept: list[Kept] = []
    doc_id = doc["id"]
    log_item(
        index,
        total,
        "document id=%s source=%s chars=%d preview=%r",
        doc_id,
        doc["source"],
        len(doc["text"]),
        preview_text(doc["text"]),
    )

    log_item(index, total, "=== Stage: genre-audience id=%s ===", doc_id)
    genre_prompt = fill_prompt_template(
        genre_template,
        num_pairs=str(config.pairs_per_document),
        raw_text=doc["text"],
    )
    parsed_pairs = complete(
        client,
        config=config,
        prompt=genre_prompt,
        temperature=config.genre_temperature,
        max_tokens=config.genre_max_tokens,
        prompt_name=f"{config.prompt_genre_audience}:{doc_id}",
        print_llm_io=print_llm_io,
        parse=lambda raw: parse_genre_audience_pairs(raw, expected=config.pairs_per_document),
        is_ok=lambda pairs: bool(pairs),
    )
    if not parsed_pairs:
        log_item(index, total, "genre-audience failed id=%s", doc_id)
        stats.generation_failures += 1
        return stats, kept

    if len(parsed_pairs) < config.pairs_per_document:
        log_item(
            index,
            total,
            "genre-audience returned %d/%d pairs id=%s",
            len(parsed_pairs),
            config.pairs_per_document,
            doc_id,
        )

    pairs = [
        PairWork(pair_index=pair_index, genre=genre, audience=audience)
        for pair_index, (genre, audience) in enumerate(parsed_pairs, start=1)
    ]
    stats.pairs += len(pairs)
    for pair in pairs:
        write_record(
            config.pairs_output,
            {
                "source_doc_id": doc_id,
                "pair_index": pair.pair_index,
                "genre": pair.genre,
                "audience": pair.audience,
            },
        )
        log_item(
            index,
            total,
            "pair id=%s p=%d genre=%r audience=%r",
            doc_id,
            pair.pair_index,
            preview_text(pair.genre),
            preview_text(pair.audience),
        )

    for pair in pairs:
        _reformulate_pair(
            doc,
            pair,
            index=index,
            total=total,
            config=config,
            client=client,
            reform_template=reform_template,
            judge_template=judge_template,
            include_extra_fields=include_extra_fields,
            print_llm_io=print_llm_io,
            stats=stats,
            kept=kept,
        )
    return stats, kept


def _reformulate_pair(
    doc: dict,
    pair: PairWork,
    *,
    index: int,
    total: int,
    config: MgaConfig,
    client: OpenAI,
    reform_template: str,
    judge_template: str,
    include_extra_fields: bool,
    print_llm_io: bool,
    stats: Stats,
    kept: list[Kept],
) -> None:
    doc_id = doc["id"]
    label = f"{doc_id}:p{pair.pair_index}"
    log_item(index, total, "=== Stage: reformulate %s ===", label)
    reform_prompt = fill_prompt_template(
        reform_template,
        genre=pair.genre,
        audience=pair.audience,
        raw_text=doc["text"],
    )
    rewritten = complete(
        client,
        config=config,
        prompt=reform_prompt,
        temperature=config.reformulate_temperature,
        max_tokens=config.reformulate_max_tokens,
        prompt_name=f"{config.prompt_reformulate}:{label}",
        print_llm_io=print_llm_io,
        parse=parse_reformulation,
        is_ok=lambda text: isinstance(text, str) and bool(text.strip()),
    )
    if not isinstance(rewritten, str) or not rewritten.strip():
        log_item(index, total, "reformulation failed %s", label)
        stats.generation_failures += 1
        write_record(
            config.rejected_output,
            {
                "source_doc_id": doc_id,
                "pair_index": pair.pair_index,
                "stage": "reformulate",
                "reason": "empty_reformulation",
                "genre": pair.genre,
                "audience": pair.audience,
            },
        )
        return

    stats.reformulated += 1
    log_item(index, total, "reformulated %s chars=%d", label, len(rewritten))

    log_item(index, total, "=== Stage: limited consistency %s ===", label)
    judge_prompt = fill_prompt_template(
        judge_template,
        raw_text=doc["text"],
        rewritten_text=rewritten,
    )
    judgment = complete(
        client,
        config=config,
        prompt=judge_prompt,
        temperature=config.judge_temperature,
        max_tokens=config.judge_max_tokens,
        prompt_name=f"{config.prompt_judge}:{label}",
        print_llm_io=print_llm_io,
        parse=parse_judgment,
        is_ok=lambda item: item is not None,
    )
    if judgment is None:
        log_item(index, total, "judger failed %s", label)
        stats.generation_failures += 1
        write_record(
            config.rejected_output,
            {
                "source_doc_id": doc_id,
                "pair_index": pair.pair_index,
                "stage": "quality_filter",
                "reason": "unparseable_judgment",
                "genre": pair.genre,
                "audience": pair.audience,
                "text": rewritten,
            },
        )
        return

    score, analysis = judgment
    log_item(index, total, "consistency %s score=%d", label, score)
    if score < config.min_consistency_score:
        stats.rejected_score += 1
        log_item(
            index,
            total,
            "reject %s reason=consistency_score score=%d threshold=%d",
            label,
            score,
            config.min_consistency_score,
        )
        write_record(
            config.rejected_output,
            {
                "source_doc_id": doc_id,
                "pair_index": pair.pair_index,
                "stage": "quality_filter",
                "reason": "consistency_score",
                "genre": pair.genre,
                "audience": pair.audience,
                "text": rewritten,
                "consistency_score": score,
                "consistency_analysis": analysis,
            },
        )
        return

    log_item(index, total, "=== Stage: heuristic cleaning %s ===", label)
    cleaned = clean_reformulation(
        doc["text"],
        rewritten,
        min_cleaned_chars=config.min_cleaned_chars,
        min_keyword_coverage=config.min_keyword_coverage,
    )
    log_item(
        index,
        total,
        "clean %s coverage=%.4f boilerplate_lines=%d kept=%s reason=%s",
        label,
        cleaned.keyword_coverage,
        cleaned.boilerplate_lines_removed,
        cleaned.kept,
        cleaned.reason,
    )
    if not cleaned.kept:
        stats.rejected_clean += 1
        write_record(
            config.rejected_output,
            {
                "source_doc_id": doc_id,
                "pair_index": pair.pair_index,
                "stage": "heuristic_cleaning",
                "reason": cleaned.reason,
                "genre": pair.genre,
                "audience": pair.audience,
                "text": cleaned.text,
                "consistency_score": score,
                "consistency_analysis": analysis,
                "keyword_coverage": round(cleaned.keyword_coverage, 4),
            },
        )
        return

    record = corpus_record(
        doc=doc,
        pair=pair,
        text=cleaned.text,
        score=score,
        analysis=analysis,
        coverage=cleaned.keyword_coverage,
        config=config,
        include_extra_fields=include_extra_fields,
    )
    kept.append(Kept(record=record, source_text=doc["text"]))
    stats.kept += 1
    log_item(index, total, "candidate %s id=%s score=%d", label, record["id"], score)


def run_pipeline(
    config: MgaConfig,
    *,
    include_extra_fields: bool,
    print_llm_io: bool,
) -> int:
    config = bind_run_output_dir(config)
    file_log_path = setup_logging(config)
    logger.info("Run directory: %s", config.output_dir)
    logger.info("Run log file: %s", file_log_path)
    logger.info(
        "model=%s pairs_per_document=%d min_consistency_score=%d "
        "min_keyword_coverage=%s reformulation=%s workers=%d print_llm_io=%s",
        config.model,
        config.pairs_per_document,
        config.min_consistency_score,
        config.min_keyword_coverage,
        config.prompt_reformulate,
        config.workers,
        print_llm_io,
    )

    logger.info("=== Stage: load documents ===")
    documents = load_documents(config.documents)
    logger.info("Loaded %d documents from %s", len(documents), config.documents)
    for i, doc in enumerate(documents, start=1):
        logger.info(
            "Doc [%d/%d] id=%s source=%s chars=%d preview=%r",
            i,
            len(documents),
            doc["id"],
            doc["source"],
            len(doc["text"]),
            preview_text(doc["text"]),
        )

    logger.info("=== Stage: cap source length ===")
    logger.info("max_source_chars=%d", config.max_source_chars)
    capped_documents: list[dict] = []
    for i, doc in enumerate(documents, start=1):
        capped_text, truncated = cap_source(doc["text"], config.max_source_chars)
        logger.info(
            "Doc [%d/%d] id=%s original_chars=%d used_chars=%d truncated=%s",
            i,
            len(documents),
            doc["id"],
            len(doc["text"]),
            len(capped_text),
            truncated,
        )
        capped = dict(doc)
        capped["text"] = capped_text
        capped_documents.append(capped)
    documents = capped_documents

    genre_template = load_text_prompt(config.prompt_genre_audience_path)
    reform_template = load_text_prompt(config.prompt_reformulate_path)
    judge_template = load_text_prompt(config.prompt_judge_path)
    client = make_client()

    logger.info("=== Stage: genre-audience, reformulate, limited consistency, clean ===")
    totals = Stats()
    pending = list(enumerate(documents))

    def _worker(idx: int, doc: dict) -> DocOutcome:
        stats, kept = process_document(
            doc,
            index=idx + 1,
            total=len(documents),
            config=config,
            client=client,
            genre_template=genre_template,
            reform_template=reform_template,
            judge_template=judge_template,
            include_extra_fields=include_extra_fields,
            print_llm_io=print_llm_io,
        )
        return DocOutcome(index=idx, stats=stats, kept=kept)

    results: list[DocOutcome] = []
    if config.workers == 1 or len(pending) == 1:
        for idx, doc in pending:
            results.append(_worker(idx, doc))
    else:
        with ThreadPoolExecutor(max_workers=config.workers) as executor:
            futures = [executor.submit(_worker, idx, doc) for idx, doc in pending]
            for future in as_completed(futures):
                results.append(future.result())

    kept_rows: list[Kept] = []
    for outcome in sorted(results, key=lambda item: item.index):
        totals.add(outcome.stats)
        kept_rows.extend(outcome.kept)

    logger.info("=== Stage: high-frequency boilerplate ===")
    hot = find_high_frequency_lines(
        [item.record["text"] for item in kept_rows],
        min_docs=config.high_freq_min_docs,
        min_fraction=config.high_freq_min_fraction,
        min_chars=config.high_freq_min_chars,
    )
    logger.info(
        "high-frequency patterns=%d candidates=%d min_docs=%d min_fraction=%s min_chars=%d",
        len(hot),
        len(kept_rows),
        config.high_freq_min_docs,
        config.high_freq_min_fraction,
        config.high_freq_min_chars,
    )
    for key in sorted(hot):
        logger.info("high-frequency line=%r", preview_text(key, max_len=120))

    for item in kept_rows:
        record = item.record
        new_text, removed = strip_normalized_lines(record["text"], hot)
        if removed:
            coverage = keyword_coverage(item.source_text, new_text)
            logger.info(
                "stripped id=%s lines=%d chars=%d coverage=%.4f",
                record["id"],
                removed,
                len(new_text),
                coverage,
            )
            too_short = len(new_text) < config.min_cleaned_chars
            low_coverage = coverage < config.min_keyword_coverage
            if too_short or low_coverage:
                reason = "too_short_after_boilerplate" if too_short else "low_keyword_coverage"
                totals.kept -= 1
                totals.rejected_clean += 1
                logger.info("reject %s after high-frequency strip reason=%s", record["id"], reason)
                write_record(
                    config.rejected_output,
                    {
                        "source_doc_id": record["source_doc_id"],
                        "pair_index": record["pair_index"],
                        "stage": "heuristic_cleaning",
                        "reason": reason,
                        "genre": record["genre"],
                        "audience": record["audience"],
                        "text": new_text,
                        "consistency_score": record["consistency_score"],
                        "keyword_coverage": round(coverage, 4),
                    },
                )
                continue
            record["text"] = new_text
            record["keyword_coverage"] = round(coverage, 4)
        write_record(config.corpus_output, record)
        logger.info(
            "wrote corpus id=%s coverage=%s score=%s",
            record["id"],
            record["keyword_coverage"],
            record["consistency_score"],
        )

    logger.info("=== Stage: write complete ===")
    logger.info(
        "documents=%d pairs=%d reformulated=%d kept=%d "
        "rejected_score=%d rejected_clean=%d generation_failures=%d",
        len(documents),
        totals.pairs,
        totals.reformulated,
        totals.kept,
        totals.rejected_score,
        totals.rejected_clean,
        totals.generation_failures,
    )
    logger.info("corpus=%s", config.corpus_output)
    logger.info("pairs=%s", config.pairs_output)
    logger.info("rejected=%s", config.rejected_output)

    if totals.kept == 0:
        logger.error("No reformulations kept")
        return 1
    if totals.generation_failures:
        logger.warning("Completed with generation failures")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file")
    parser.add_argument(
        "--include-extra-fields",
        action="store_true",
        help="Include analysis, model, generated_at, and reformulation prompt in corpus JSONL",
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
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
