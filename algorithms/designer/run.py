#!/usr/bin/env python3
"""DESIGNER: design-logic-guided multidisciplinary question synthesis (quick run)."""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.config import DesignerConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.io_utils import (  # noqa: E402
    append_jsonl,
    fill_prompt_template,
    load_benchmarks,
    load_documents,
    load_questions,
    load_text_prompt,
)
from lib.parse import parse_logic, parse_response, parse_synthesis  # noqa: E402
from lib.similarity import (  # noqa: E402
    dedup_logics,
    has_ngram_overlap,
    minhash_jaccard,
    minhash_signature,
    overlap_score,
    tokenize,
)

logger = logging.getLogger(__name__)

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
FILE_LOG_LEVEL = "DEBUG"
_THINK = re.compile(r"(?is)<(?:think|thinking|reasoning)>.*?</(?:think|thinking|reasoning)>")
_ATTEMPTS = 2


@dataclass
class Stats:
    logics: int = 0
    logics_deduped: int = 0
    synthesized: int = 0
    kept: int = 0
    rejected_filter: int = 0
    generation_failures: int = 0


def setup_logging(config: DesignerConfig) -> Path:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)
    console = logging.StreamHandler()
    console.setLevel(getattr(logging, LOG_LEVEL.upper()))
    console.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root.addHandler(console)
    file_handler = logging.FileHandler(config.run_log, mode="w", encoding="utf-8")
    file_handler.setLevel(getattr(logging, FILE_LOG_LEVEL.upper()))
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root.addHandler(file_handler)
    return config.run_log


DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_REASONING_EFFORTS = frozenset({"low", "medium", "high", "minimal", "none"})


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
        return {"max_tokens": reasoning}
    if isinstance(reasoning, str):
        return {"effort": reasoning}
    if isinstance(reasoning, dict):
        return reasoning
    raise TypeError(f"unsupported reasoning type {type(reasoning).__name__}")


def normalize_openai_reasoning_effort(reasoning: Any) -> str | None:
    if reasoning is None:
        return None
    if isinstance(reasoning, bool):
        return None if reasoning else "none"
    if isinstance(reasoning, str) and reasoning in OPENAI_REASONING_EFFORTS:
        return reasoning
    if isinstance(reasoning, dict):
        effort = reasoning.get("effort")
        if isinstance(effort, str) and effort in OPENAI_REASONING_EFFORTS:
            return effort
    return None


def log_llm_io(kind: str, prompt_name: str, text: str, *, enabled: bool) -> None:
    if not enabled:
        return
    stage = prompt_name.upper()
    logger.info("=== %s %s BEGIN ===\n%s\n=== %s %s END ===", stage, kind, text, stage, kind)


def strip_think(text: str) -> str:
    return _THINK.sub("", text).strip()


def chat_with_retry(
    client: OpenAI,
    *,
    config: DesignerConfig,
    prompt: str,
    prompt_name: str,
    temperature: float,
    max_tokens: int,
    print_llm_io: bool,
    parse_fn: Callable[[str], Any],
) -> Any:
    last_error: Exception | None = None
    for attempt in range(1, _ATTEMPTS + 1):
        log_llm_io("PROMPT", prompt_name, prompt, enabled=print_llm_io)
        try:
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
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("%s call failed attempt %d: %s", prompt_name, attempt, exc)
            continue
        text = strip_think(raw)
        log_llm_io("RESPONSE", prompt_name, text, enabled=print_llm_io)
        try:
            return parse_fn(text)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("%s parse failed attempt %d: %s", prompt_name, attempt, exc)
    assert last_error is not None
    raise last_error


def format_candidate_logics(logics: list[dict]) -> str:
    parts: list[str] = []
    for logic in logics:
        steps = "\n".join(f"  - {s}" for s in logic["steps"])
        parts.append(
            f"logic_id: {logic['logic_id']}\n"
            f"discipline: {logic['discipline']}\n"
            f"difficulty: {logic['difficulty']}\n"
            f"summary: {logic['summary']}\n"
            f"steps:\n{steps}"
        )
    return "\n\n".join(parts)


def run_pipeline(
    config: DesignerConfig,
    *,
    print_llm_io: bool = False,
    include_extra_fields: bool = False,
) -> int:
    setup_logging(config)
    logger.info("DESIGNER quick run starting model=%s", config.model)

    questions = load_questions(config.questions)
    documents = load_documents(config.documents)
    benchmarks = load_benchmarks(config.benchmarks)
    logger.info(
        "loaded questions=%d documents=%d benchmarks=%d",
        len(questions),
        len(documents),
        len(benchmarks),
    )

    prompts = {
        "extract": load_text_prompt(config.prompt_extract_logic_path),
        "synth": load_text_prompt(config.prompt_select_and_synthesize_path),
        "response": load_text_prompt(config.prompt_synthesize_response_path),
    }
    client = make_client()
    stats = Stats()

    raw_logics: list[dict] = []
    logger.info("stage extract design logics")
    for q in questions:
        try:
            logic = chat_with_retry(
                client,
                config=config,
                prompt=fill_prompt_template(
                    prompts["extract"],
                    question=q["question"],
                    discipline=q["discipline"],
                    difficulty=q["difficulty"],
                ),
                prompt_name="extract_logic",
                temperature=config.extract_temperature,
                max_tokens=config.extract_max_tokens,
                print_llm_io=print_llm_io,
                parse_fn=lambda raw, seed_id=q["id"]: parse_logic(raw, seed_id=seed_id),
            )
            raw_logics.append(logic)
            stats.logics += 1
            logger.info("extracted %s from %s", logic["logic_id"], q["id"])
        except Exception as exc:  # noqa: BLE001
            stats.generation_failures += 1
            append_jsonl(
                config.rejected_output,
                {
                    "stage": "extract_logic",
                    "reason": "extract_failed",
                    "seed_question_id": q["id"],
                    "error": str(exc),
                },
            )
            logger.warning("extract failed for %s: %s", q["id"], exc)

    logics, rejected_logics = dedup_logics(
        raw_logics, threshold=config.logic_dedup_threshold
    )
    stats.logics_deduped = len(rejected_logics)
    for row in rejected_logics:
        append_jsonl(config.rejected_output, row)
    for logic in logics:
        append_jsonl(config.logics_output, logic)
    logger.info("logics kept=%d dedup_rejected=%d", len(logics), len(rejected_logics))
    if not logics:
        logger.error("no design logics available")
        return 1

    kept_signatures: list[list[int]] = []
    logger.info("stage synthesize questions + responses")
    for doc in documents:
        doc_tokens = tokenize(doc["text"])
        scored = sorted(
            (
                (
                    overlap_score(
                        doc_tokens,
                        tokenize(logic["summary"] + " " + " ".join(logic["steps"])),
                    ),
                    logic,
                )
                for logic in logics
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        candidates = [logic for _, logic in scored[: config.retrieve_k]]
        if not candidates:
            candidates = logics[: config.retrieve_k]
        logger.info(
            "doc %s candidates=%s",
            doc["id"],
            [c["logic_id"] for c in candidates],
        )
        try:
            synthesis = chat_with_retry(
                client,
                config=config,
                prompt=fill_prompt_template(
                    prompts["synth"],
                    document=doc["text"],
                    candidate_logics=format_candidate_logics(candidates),
                ),
                prompt_name="select_and_synthesize",
                temperature=config.synth_temperature,
                max_tokens=config.synth_max_tokens,
                print_llm_io=print_llm_io,
                parse_fn=parse_synthesis,
            )
        except Exception as exc:  # noqa: BLE001
            stats.generation_failures += 1
            append_jsonl(
                config.rejected_output,
                {
                    "stage": "select_and_synthesize",
                    "reason": "synth_failed",
                    "source_doc_id": doc["id"],
                    "error": str(exc),
                },
            )
            continue

        selected_id = synthesis["selected_logic_id"]
        if selected_id not in {c["logic_id"] for c in candidates}:
            # tolerate model drift: keep if any known logic id substring matches
            match = next(
                (c for c in candidates if c["logic_id"] in selected_id or selected_id in c["logic_id"]),
                candidates[0],
            )
            selected_id = match["logic_id"]
            synthesis["selected_logic_id"] = selected_id

        stats.synthesized += 1
        question = synthesis["question"]

        if has_ngram_overlap(question, benchmarks, n=config.decontam_ngram):
            stats.rejected_filter += 1
            append_jsonl(
                config.rejected_output,
                {
                    "stage": "decontam",
                    "reason": "ngram_overlap",
                    "source_doc_id": doc["id"],
                    "question": question,
                },
            )
            logger.info("reject %s decontam", doc["id"])
            continue

        sig = minhash_signature(question)
        if any(minhash_jaccard(sig, prev) >= config.minhash_threshold for prev in kept_signatures):
            stats.rejected_filter += 1
            append_jsonl(
                config.rejected_output,
                {
                    "stage": "minhash",
                    "reason": "near_duplicate_question",
                    "source_doc_id": doc["id"],
                    "question": question,
                },
            )
            logger.info("reject %s minhash", doc["id"])
            continue

        try:
            response = chat_with_retry(
                client,
                config=config,
                prompt=fill_prompt_template(
                    prompts["response"],
                    document=doc["text"],
                    question=question,
                ),
                prompt_name="synthesize_response",
                temperature=config.response_temperature,
                max_tokens=config.response_max_tokens,
                print_llm_io=print_llm_io,
                parse_fn=parse_response,
            )
        except Exception as exc:  # noqa: BLE001
            stats.generation_failures += 1
            append_jsonl(
                config.rejected_output,
                {
                    "stage": "synthesize_response",
                    "reason": "response_failed",
                    "source_doc_id": doc["id"],
                    "question": question,
                    "error": str(exc),
                },
            )
            continue

        record = {
            "id": f"{doc['id']}__{selected_id}",
            "source_doc_id": doc["id"],
            "logic_id": selected_id,
            "question": question,
            "chain_of_thought": response["chain_of_thought"],
            "answer": response["answer"],
        }
        if include_extra_fields:
            record.update(
                {
                    "model": config.model,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "rationale": synthesis.get("rationale", ""),
                    "source": doc["source"],
                }
            )
        append_jsonl(config.corpus_output, record)
        kept_signatures.append(sig)
        stats.kept += 1
        logger.info("KEEP %s q=%s", doc["id"], question[:80])

    logger.info(
        "done kept=%d synthesized=%d logics=%d dedup=%d filter_rej=%d gen_fail=%d",
        stats.kept,
        stats.synthesized,
        stats.logics,
        stats.logics_deduped,
        stats.rejected_filter,
        stats.generation_failures,
    )
    if stats.kept == 0:
        return 1
    if stats.generation_failures > 0:
        return 1
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DESIGNER data pipeline (quick run)")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    parser.add_argument("--include-extra-fields", action="store_true")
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
