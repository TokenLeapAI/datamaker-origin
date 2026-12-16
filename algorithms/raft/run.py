#!/usr/bin/env python3
"""RAFT: domain-RAG data curation / synthesis (minimal quick run)."""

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

from lib.api_zoo import chunk_api_documents, load_api_zoo  # noqa: E402
from lib.chunk import Chunk, chunk_documents, semantic_chunk_documents  # noqa: E402
from lib.config import RaftConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.cot import parse_cot_answer  # noqa: E402
from lib.io_utils import (  # noqa: E402
    append_jsonl,
    fill_prompt_template,
    load_documents,
    load_done_triplet_keys,
    load_text_prompt,
)
from lib.questions import parse_questions  # noqa: E402
from lib.triplet import (  # noqa: E402
    build_context_field,
    build_instruction,
    new_triplet_id,
    select_context_docs,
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
EMBEDDING_BATCH_SIZE = 64

MINIMUM_TRIPLET_KEYS = (
    "id",
    "type",
    "chunk_id",
    "question",
    "context",
    "oracle_context",
    "cot_answer",
    "instruction",
    "oracle_included",
)
EXTRA_TRIPLET_KEYS = ("model", "generated_at", "source_doc_id")
MINIMUM_COMPLETION_KEYS = ("prompt", "completion")


class OpenAIEmbeddingsClient:
    """Thin OpenAI-compatible embeddings wrapper for SemanticChunker."""

    def __init__(self, client: OpenAI):
        self._client = client

    def embed_documents(
        self,
        texts: list[str],
        *,
        model: str | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        if not model or not model.strip():
            raise ValueError("embedding model is required")
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch = texts[start : start + EMBEDDING_BATCH_SIZE]
            response = self._client.embeddings.create(model=model, input=batch)
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend(list(item.embedding) for item in ordered)
        return vectors

    def embed_query(
        self,
        text: str,
        *,
        model: str | None = None,
    ) -> list[float]:
        return self.embed_documents([text], model=model)[0]


def setup_logging(config: RaftConfig) -> Path:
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
    config: RaftConfig,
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
    config: RaftConfig,
    record: dict,
    include_extra_fields: bool,
    done: set[tuple[int, str]],
) -> None:
    key = (int(record["chunk_id"]), str(record["question"]))
    triplet = project_record(
        record,
        MINIMUM_TRIPLET_KEYS,
        EXTRA_TRIPLET_KEYS,
        include_extra=include_extra_fields,
    )
    completion = {
        "prompt": record["instruction"],
        "completion": record["cot_answer"],
    }
    with _write_lock:
        if key in done:
            return
        append_jsonl(config.triplets_output, triplet)
        append_jsonl(config.completion_output, completion)
        done.add(key)


def generate_questions_for_chunk(
    chunk: Chunk,
    *,
    index: int,
    total: int,
    config: RaftConfig,
    client: OpenAI,
    question_template: str,
    print_llm_io: bool,
) -> list[str]:
    prompt = fill_prompt_template(
        question_template,
        num_questions=str(config.questions_per_chunk),
        chunk=chunk.text,
    )
    log_item(
        index,
        total,
        "generate questions chunk_id=%d source=%s preview=%r",
        chunk.chunk_id,
        chunk.source_doc_id,
        preview_text(chunk.text),
    )
    try:
        raw = chat(
            client,
            config=config,
            prompt=prompt,
            temperature=config.question_temperature,
            max_tokens=config.question_max_tokens,
            prompt_name=config.prompt_generate_questions,
            print_llm_io=print_llm_io,
        )
    except Exception as exc:  # noqa: BLE001 — per-chunk failure
        log_item(index, total, "question LLM error: %s", exc)
        return []

    questions = parse_questions(raw, expected=config.questions_per_chunk)
    log_item(index, total, "parsed %d question(s)", len(questions))
    for qi, q in enumerate(questions, start=1):
        log_item(index, total, "question[%d]=%r", qi, preview_text(q))
    return questions


def build_one_triplet(
    *,
    chunk: Chunk,
    question: str,
    all_chunk_texts: list[str],
    config: RaftConfig,
    client: OpenAI,
    cot_template: str,
    rng: random.Random,
    print_llm_io: bool,
    index: int,
    total: int,
) -> dict | None:
    try:
        bundle = select_context_docs(
            chunks=all_chunk_texts,
            chunk_id=chunk.chunk_id,
            num_distract=config.distractors,
            oracle_probability=config.oracle_probability,
            rng=rng,
        )
    except ValueError as exc:
        log_item(index, total, "distractor error: %s", exc)
        return None

    log_item(
        index,
        total,
        "context docs=%d oracle_included=%s q=%r",
        len(bundle.docs),
        bundle.oracle_included,
        preview_text(question),
    )

    cot_prompt = fill_prompt_template(
        cot_template,
        question=question,
        context=chunk.text,
    )
    try:
        raw_cot = chat(
            client,
            config=config,
            prompt=cot_prompt,
            temperature=config.cot_temperature,
            max_tokens=config.cot_max_tokens,
            prompt_name=config.prompt_generate_cot_answer,
            print_llm_io=print_llm_io,
        )
    except Exception as exc:  # noqa: BLE001
        log_item(index, total, "answer LLM error: %s", exc)
        return None

    cot_answer = parse_cot_answer(raw_cot)
    if cot_answer is None:
        log_item(index, total, "empty answer; skip")
        return None

    instruction = build_instruction(bundle.docs, question)
    now = datetime.now(timezone.utc).isoformat()
    return {
        "id": new_triplet_id(),
        "type": config.triplet_type,
        "chunk_id": chunk.chunk_id,
        "question": question,
        "context": build_context_field(bundle.docs),
        "oracle_context": chunk.text,
        "cot_answer": cot_answer,
        "instruction": instruction,
        "oracle_included": bundle.oracle_included,
        "model": config.model,
        "generated_at": now,
        "source_doc_id": chunk.source_doc_id,
    }


def process_chunk(
    chunk: Chunk,
    *,
    index: int,
    total: int,
    all_chunk_texts: list[str],
    config: RaftConfig,
    client: OpenAI,
    question_template: str,
    cot_template: str,
    rng: random.Random,
    done: set[tuple[int, str]],
    include_extra_fields: bool,
    print_llm_io: bool,
) -> tuple[int, int]:
    """Return (successes, failures) for this chunk."""
    questions = generate_questions_for_chunk(
        chunk,
        index=index,
        total=total,
        config=config,
        client=client,
        question_template=question_template,
        print_llm_io=print_llm_io,
    )
    if not questions:
        log_item(index, total, "no questions; fail chunk_id=%d", chunk.chunk_id)
        return 0, 1

    successes = 0
    failures = 0
    for question in questions:
        key = (chunk.chunk_id, question)
        if key in done:
            log_item(
                index,
                total,
                "skip existing chunk_id=%d q=%r",
                chunk.chunk_id,
                preview_text(question),
            )
            continue
        record = build_one_triplet(
            chunk=chunk,
            question=question,
            all_chunk_texts=all_chunk_texts,
            config=config,
            client=client,
            cot_template=cot_template,
            rng=rng,
            print_llm_io=print_llm_io,
            index=index,
            total=total,
        )
        if record is None:
            failures += 1
            continue
        write_outputs(
            config=config,
            record=record,
            include_extra_fields=include_extra_fields,
            done=done,
        )
        successes += 1
        log_item(index, total, "wrote triplet id=%s", record["id"])
    return successes, failures


def run_pipeline(
    config: RaftConfig,
    *,
    include_extra_fields: bool,
    print_llm_io: bool,
) -> int:
    config = bind_run_output_dir(config)
    file_log_path = setup_logging(config)
    logger.info("Run directory: %s", config.output_dir)
    logger.info("Run log file: %s", file_log_path)

    logger.info("=== Stage: load documents ===")
    logger.info("doctype=%s", config.doctype)
    if config.doctype == "api":
        documents = load_api_zoo(config.documents)
    else:
        documents = load_documents(config.documents)
    logger.info("Loaded %d documents from %s", len(documents), config.documents)
    for i, doc in enumerate(documents, start=1):
        logger.info(
            "Doc [%d/%d] id=%s preview=%r",
            i,
            len(documents),
            doc["id"],
            preview_text(doc["text"]),
        )

    logger.info("=== Stage: chunk ===")
    if config.doctype == "api":
        chunks = chunk_api_documents(documents)
        logger.info(
            "Produced %d API chunks (one per API entry; "
            "chunker=%s chunk_size=%d embedding_model=%s unused)",
            len(chunks),
            config.chunker,
            config.chunk_size,
            config.embedding_model,
        )
    elif config.chunker == "semantic":
        embed_client = OpenAIEmbeddingsClient(make_client())
        chunks = semantic_chunk_documents(
            documents,
            chunk_size=config.chunk_size,
            embedding_model=config.embedding_model,
            embeddings_client=embed_client,
        )
        logger.info(
            "Produced %d chunks (chunker=semantic via OpenAI-compatible "
            "embedding_model=%s chunk_size=%d → "
            "number_of_chunks≈ceil(len(text)/chunk_size))",
            len(chunks),
            config.embedding_model,
            config.chunk_size,
        )
    else:
        chunks = chunk_documents(documents, chunk_size=config.chunk_size)
        logger.info(
            "Produced %d chunks (chunker=whitespace chunk_size=%d tokens)",
            len(chunks),
            config.chunk_size,
        )
    if len(chunks) < config.distractors + 1:
        raise ValueError(
            f"Need at least distractors+1={config.distractors + 1} chunks; "
            f"got {len(chunks)}. Lower distractors or add more "
            f"{'API entries' if config.doctype == 'api' else 'input text'}."
        )
    for ch in chunks:
        logger.info(
            "Chunk %d source=%s tokens~ preview=%r",
            ch.chunk_id,
            ch.source_doc_id,
            preview_text(ch.text),
        )

    done = load_done_triplet_keys(config.triplets_output)
    logger.info("Existing triplet keys: %d", len(done))

    if config.random_seed is None:
        resolved_seed = random.SystemRandom().randint(0, 2**31 - 1)
        logger.info("RNG seed (auto-generated): %d", resolved_seed)
    else:
        resolved_seed = config.random_seed
        logger.info("RNG seed: %d", resolved_seed)
    rng = random.Random(resolved_seed)

    question_template = load_text_prompt(config.prompt_generate_questions_path)
    cot_template = load_text_prompt(config.prompt_generate_cot_answer_path)
    client = make_client()
    all_chunk_texts = [c.text for c in chunks]

    logger.info("=== Stage: synthesize Q / distractors / answer ===")
    logger.info(
        "questions_per_chunk=%d distractors=%d oracle_probability=%.2f workers=%d",
        config.questions_per_chunk,
        config.distractors,
        config.oracle_probability,
        config.workers,
    )

    total_success = 0
    total_failure = 0
    pending = list(enumerate(chunks))

    def _worker(idx: int, chunk: Chunk, worker_rng: random.Random) -> tuple[int, int]:
        return process_chunk(
            chunk,
            index=idx + 1,
            total=len(chunks),
            all_chunk_texts=all_chunk_texts,
            config=config,
            client=client,
            question_template=question_template,
            cot_template=cot_template,
            rng=worker_rng,
            done=done,
            include_extra_fields=include_extra_fields,
            print_llm_io=print_llm_io,
        )

    results: list[tuple[int, int]] = []
    if config.workers == 1 or len(pending) == 1:
        for idx, chunk in pending:
            worker_rng = random.Random(rng.random())
            results.append(_worker(idx, chunk, worker_rng))
    else:
        with ThreadPoolExecutor(max_workers=config.workers) as executor:
            futures = []
            for idx, chunk in pending:
                worker_rng = random.Random(rng.random())
                futures.append(executor.submit(_worker, idx, chunk, worker_rng))
            for future in as_completed(futures):
                results.append(future.result())

    for successes, failures in results:
        total_success += successes
        total_failure += failures

    logger.info("=== Stage: write complete ===")
    logger.info(
        "triplets_written=%d failures=%d triplets=%s completion=%s",
        total_success,
        total_failure,
        config.triplets_output,
        config.completion_output,
    )

    if total_success == 0 and total_failure > 0:
        logger.error("All synthesis attempts failed; no new output")
        return 1
    if total_failure > 0:
        logger.warning("Completed with some failures")
        return 1
    if total_success == 0 and len(done) > 0:
        logger.info("No new triplets; prior output retained")
        return 0
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file")
    parser.add_argument(
        "--include-extra-fields",
        action="store_true",
        help="Include model, generated_at, source_doc_id in triplet JSONL",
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
