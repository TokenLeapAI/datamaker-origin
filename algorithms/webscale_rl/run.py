#!/usr/bin/env python3
"""Webscale-RL: pretraining docs → verifiable RL QA pairs (minimal quick run)."""

from __future__ import annotations

import argparse
import logging
import os
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.config import WebscaleRlConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.domains import ALL_DOMAINS  # noqa: E402
from lib.fewshot import FewShotLibrary  # noqa: E402
from lib.heuristic import passes_min_tokens, token_count  # noqa: E402
from lib.io_utils import (  # noqa: E402
    append_jsonl,
    fill_prompt_template,
    load_documents,
    load_text_prompt,
)
from lib.parse import (  # noqa: E402
    apply_has_context_standin,
    checker_passes,
    parse_checker,
    parse_filter,
    parse_generator,
    parse_identifier,
)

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
    "original_material",
    "domain",
    "persona",
    "question",
    "answer",
)
EXTRA_CORPUS_KEYS = (
    "model",
    "generated_at",
    "filter_thought",
    "checker_thought",
    "has_context",
    "answer_correctness",
    "info_leakage",
)


@dataclass
class Stats:
    heuristic_rejected: int = 0
    filter_rejected: int = 0
    identify_failed: int = 0
    generated: int = 0
    kept: int = 0
    checker_rejected: int = 0
    generation_failures: int = 0

    def add(self, other: "Stats") -> None:
        for name in (
            "heuristic_rejected",
            "filter_rejected",
            "identify_failed",
            "generated",
            "kept",
            "checker_rejected",
            "generation_failures",
        ):
            setattr(self, name, getattr(self, name) + getattr(other, name))


@dataclass
class DocOutcome:
    index: int
    stats: Stats
    kept: list[dict] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)


def setup_logging(config: WebscaleRlConfig) -> Path:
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


def normalize_openrouter_reasoning(reasoning: Any) -> dict[str, Any] | None:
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
    if reasoning is None:
        return None
    if isinstance(reasoning, bool):
        return None if reasoning else "none"
    if isinstance(reasoning, int):
        logger.warning(
            "Ignoring integer reasoning budget (%s); OpenAI uses reasoning_effort.",
            reasoning,
        )
        return None
    if isinstance(reasoning, str):
        if reasoning in OPENAI_REASONING_EFFORTS:
            return reasoning
        logger.warning("Ignoring unsupported OpenAI reasoning_effort %r", reasoning)
        return None
    if isinstance(reasoning, dict):
        effort = reasoning.get("effort")
        if isinstance(effort, str) and effort in OPENAI_REASONING_EFFORTS:
            return effort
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


def strip_think(text: str) -> str:
    return _THINK.sub("", text).strip()


def chat(
    client: OpenAI,
    *,
    config: WebscaleRlConfig,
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
    return strip_think(raw)


def chat_with_retry(
    client: OpenAI,
    *,
    config: WebscaleRlConfig,
    prompt: str,
    prompt_name: str,
    temperature: float,
    max_tokens: int,
    print_llm_io: bool,
    parse_fn: Callable[[str], Any],
) -> Any:
    last_error: Exception | None = None
    for attempt in range(1, _ATTEMPTS + 1):
        try:
            text = chat(
                client,
                config=config,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                prompt_name=prompt_name,
                print_llm_io=print_llm_io,
            )
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("%s call failed attempt %d: %s", prompt_name, attempt, exc)
            continue
        try:
            return parse_fn(text)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("%s parse failed attempt %d: %s", prompt_name, attempt, exc)
    assert last_error is not None
    raise last_error


def process_document(
    *,
    index: int,
    total: int,
    doc: dict,
    config: WebscaleRlConfig,
    client: OpenAI,
    prompts: dict[str, str],
    fewshot: FewShotLibrary,
    rng: random.Random,
    print_llm_io: bool,
    include_extra_fields: bool,
) -> DocOutcome:
    stats = Stats()
    outcome = DocOutcome(index=index, stats=stats)
    doc_id = doc["id"]
    material = doc["text"]
    source = doc["source"]
    log_item(
        index,
        total,
        "doc id=%s source=%s tokens=%d preview=%s",
        doc_id,
        source,
        token_count(material),
        preview_text(material),
    )

    if not passes_min_tokens(material, min_tokens=config.min_tokens):
        stats.heuristic_rejected += 1
        outcome.rejected.append(
            {
                "source_doc_id": doc_id,
                "stage": "heuristic_filter",
                "reason": "too_short",
                "token_count": token_count(material),
                "min_tokens": config.min_tokens,
            }
        )
        log_item(index, total, "reject heuristic too_short")
        return outcome

    try:
        filter_result = chat_with_retry(
            client,
            config=config,
            prompt=fill_prompt_template(prompts["filter"], material=material),
            prompt_name="filter",
            temperature=config.filter_temperature,
            max_tokens=config.filter_max_tokens,
            print_llm_io=print_llm_io,
            parse_fn=parse_filter,
        )
    except Exception as exc:  # noqa: BLE001
        stats.generation_failures += 1
        outcome.rejected.append(
            {
                "source_doc_id": doc_id,
                "stage": "filter",
                "reason": "filter_parsing_error",
                "error": str(exc),
            }
        )
        log_item(index, total, "filter failed: %s", exc)
        return outcome

    if filter_result["qualified"] != "Y":
        stats.filter_rejected += 1
        outcome.rejected.append(
            {
                "source_doc_id": doc_id,
                "stage": "filter",
                "reason": "filter_fail",
                "thought": filter_result.get("thought", ""),
            }
        )
        log_item(index, total, "reject filter unqualified")
        return outcome

    try:
        identified = chat_with_retry(
            client,
            config=config,
            prompt=fill_prompt_template(
                prompts["identifier"],
                material=material,
                all_domains=", ".join(ALL_DOMAINS),
            ),
            prompt_name="identifier",
            temperature=config.identifier_temperature,
            max_tokens=config.identifier_max_tokens,
            print_llm_io=print_llm_io,
            parse_fn=lambda raw: parse_identifier(raw, max_personas=config.max_personas),
        )
    except Exception as exc:  # noqa: BLE001
        stats.identify_failed += 1
        stats.generation_failures += 1
        outcome.rejected.append(
            {
                "source_doc_id": doc_id,
                "stage": "identifier",
                "reason": "identifier_parsing_error",
                "error": str(exc),
            }
        )
        log_item(index, total, "identifier failed: %s", exc)
        return outcome

    domain = identified["domain"]
    personas: list[str] = identified["personas"]
    log_item(index, total, "identified domain=%s personas=%s", domain, personas)

    for persona_index, persona in enumerate(personas, start=1):
        try:
            examples = fewshot.sample(config.num_fewshot, domain, rng=rng)
            few_shot_example = fewshot.format_examples(examples)
            generated = chat_with_retry(
                client,
                config=config,
                prompt=fill_prompt_template(
                    prompts["generator"],
                    material=material,
                    few_shot_example=few_shot_example,
                    persona=persona,
                ),
                prompt_name="generator",
                temperature=config.generator_temperature,
                max_tokens=config.generator_max_tokens,
                print_llm_io=print_llm_io,
                parse_fn=parse_generator,
            )
        except Exception as exc:  # noqa: BLE001
            stats.generation_failures += 1
            outcome.rejected.append(
                {
                    "source_doc_id": doc_id,
                    "stage": "generator",
                    "reason": "generator_parsing_error",
                    "domain": domain,
                    "persona": persona,
                    "error": str(exc),
                }
            )
            log_item(index, total, "persona %d generate failed: %s", persona_index, exc)
            continue

        stats.generated += 1
        question = generated["question"]
        answer = generated["answer"]

        try:
            checked = chat_with_retry(
                client,
                config=config,
                prompt=fill_prompt_template(
                    prompts["checker"],
                    material=material,
                    question=question,
                    answer=answer,
                ),
                prompt_name="checker",
                temperature=config.checker_temperature,
                max_tokens=config.checker_max_tokens,
                print_llm_io=print_llm_io,
                parse_fn=parse_checker,
            )
        except Exception as exc:  # noqa: BLE001
            stats.generation_failures += 1
            outcome.rejected.append(
                {
                    "source_doc_id": doc_id,
                    "stage": "checker",
                    "reason": "checker_parsing_error",
                    "domain": domain,
                    "persona": persona,
                    "question": question,
                    "answer": answer,
                    "error": str(exc),
                }
            )
            log_item(index, total, "persona %d checker failed: %s", persona_index, exc)
            continue

        checked = apply_has_context_standin(checked, question)
        if not checker_passes(checked):
            stats.checker_rejected += 1
            outcome.rejected.append(
                {
                    "source_doc_id": doc_id,
                    "stage": "checker",
                    "reason": "quality_fail",
                    "domain": domain,
                    "persona": persona,
                    "question": question,
                    "answer": answer,
                    "has_context": checked["has_context"],
                    "answer_correctness": checked["answer_correctness"],
                    "info_leakage": checked["info_leakage"],
                    "thought": checked.get("thought", ""),
                }
            )
            log_item(
                index,
                total,
                "persona %d reject checker ctx=%s correct=%s leak=%s",
                persona_index,
                checked["has_context"],
                checked["answer_correctness"],
                checked["info_leakage"],
            )
            continue

        record = {
            "id": f"{doc_id}__p{persona_index}",
            "source_doc_id": doc_id,
            "original_material": material,
            "domain": domain,
            "persona": persona,
            "question": question,
            "answer": answer,
        }
        if include_extra_fields:
            record.update(
                {
                    "model": config.model,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "filter_thought": filter_result.get("thought", ""),
                    "checker_thought": checked.get("thought", ""),
                    "has_context": checked["has_context"],
                    "answer_correctness": checked["answer_correctness"],
                    "info_leakage": checked["info_leakage"],
                }
            )
        for key in MINIMUM_CORPUS_KEYS:
            if key not in record:
                raise RuntimeError(f"missing corpus key {key}")
        if include_extra_fields:
            for key in EXTRA_CORPUS_KEYS:
                if key not in record:
                    raise RuntimeError(f"missing extra key {key}")
        stats.kept += 1
        outcome.kept.append(record)
        log_item(
            index,
            total,
            "persona %d KEEP q=%s",
            persona_index,
            preview_text(question, max_len=60),
        )

    return outcome


def run_pipeline(
    config: WebscaleRlConfig,
    *,
    print_llm_io: bool = False,
    include_extra_fields: bool = False,
) -> int:
    setup_logging(config)
    logger.info("Webscale-RL quick run starting")
    logger.info("output_dir=%s model=%s", config.output_dir, config.model)

    documents = load_documents(config.documents)
    logger.info("loaded %d documents", len(documents))

    prompts = {
        "filter": load_text_prompt(config.prompt_filter_path),
        "identifier": load_text_prompt(config.prompt_identifier_path),
        "generator": load_text_prompt(config.prompt_generator_path),
        "checker": load_text_prompt(config.prompt_checker_path),
    }
    fewshot_template = load_text_prompt(config.prompt_fewshot_example_path)
    fewshot = FewShotLibrary(config.fewshot_dir, fewshot_template)
    client = make_client()
    total = len(documents)
    stats = Stats()

    def _work(item: tuple[int, dict]) -> DocOutcome:
        idx, doc = item
        doc_rng = random.Random(config.seed + idx * 1009)
        return process_document(
            index=idx,
            total=total,
            doc=doc,
            config=config,
            client=client,
            prompts=prompts,
            fewshot=fewshot,
            rng=doc_rng,
            print_llm_io=print_llm_io,
            include_extra_fields=include_extra_fields,
        )

    outcomes: list[DocOutcome] = []
    indexed = list(enumerate(documents, start=1))
    if config.workers == 1:
        for item in indexed:
            outcomes.append(_work(item))
    else:
        with ThreadPoolExecutor(max_workers=config.workers) as executor:
            futures = {executor.submit(_work, item): item[0] for item in indexed}
            by_index: dict[int, DocOutcome] = {}
            for future in as_completed(futures):
                result = future.result()
                by_index[result.index] = result
            outcomes = [by_index[i] for i in sorted(by_index)]

    for outcome in outcomes:
        stats.add(outcome.stats)
        with _write_lock:
            for record in outcome.kept:
                append_jsonl(config.corpus_output, record)
            for record in outcome.rejected:
                append_jsonl(config.rejected_output, record)

    logger.info(
        "write complete kept=%d generated=%d heuristic_rej=%d filter_rej=%d "
        "identify_fail=%d checker_rej=%d gen_fail=%d",
        stats.kept,
        stats.generated,
        stats.heuristic_rejected,
        stats.filter_rejected,
        stats.identify_failed,
        stats.checker_rejected,
        stats.generation_failures,
    )
    logger.info("corpus=%s", config.corpus_output)
    if stats.kept == 0:
        logger.error("no QA pairs kept")
        return 1
    if stats.generation_failures > 0:
        logger.error("completed with generation failures")
        return 1
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Webscale-RL data pipeline (quick run)")
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML config (e.g. io_data/config/quick.yaml)",
    )
    parser.add_argument(
        "--print-llm-io",
        action="store_true",
        help="Print full LLM prompts and responses (off by default)",
    )
    parser.add_argument(
        "--include-extra-fields",
        action="store_true",
        help="Add provenance fields on kept corpus rows",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = load_config(args.config.resolve())
        config = bind_run_output_dir(config)
        return run_pipeline(
            config,
            print_llm_io=args.print_llm_io,
            include_extra_fields=args.include_extra_fields,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
