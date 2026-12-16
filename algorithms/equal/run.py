#!/usr/bin/env python3
"""EQUAL: MAB document selection + QA extraction for instruction tuning (quick run)."""

from __future__ import annotations

import argparse
import json
import logging
import math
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

from lib.cluster_mab import build_clusters, kmeans, select_cluster  # noqa: E402
from lib.config import EqualConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.embed import TfidfSpace, average_vectors, ot_similarity  # noqa: E402
from lib.io_utils import (  # noqa: E402
    append_jsonl,
    fill_prompt_template,
    load_documents,
    load_reference,
    load_text_prompt,
)
from lib.parse import parse_pairs  # noqa: E402

logger = logging.getLogger(__name__)

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
FILE_LOG_LEVEL = "DEBUG"
_THINK = re.compile(r"(?is)<(?:think|thinking|reasoning)>.*?</(?:think|thinking|reasoning)>")
_ATTEMPTS = 2


@dataclass
class Stats:
    warmup_docs: int = 0
    pulls: int = 0
    extracted_pairs: int = 0
    kept_pairs: int = 0
    empty_extracts: int = 0
    generation_failures: int = 0


def setup_logging(config: EqualConfig) -> Path:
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
    config: EqualConfig,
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
            if not isinstance(raw, str):
                raw = str(raw)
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


def extract_and_refine(
    *,
    client: OpenAI,
    config: EqualConfig,
    prompts: dict[str, str],
    document: dict,
    print_llm_io: bool,
) -> list[dict[str, str]]:
    pairs = chat_with_retry(
        client,
        config=config,
        prompt=fill_prompt_template(prompts["extract"], document=document["text"]),
        prompt_name="extract",
        temperature=config.extract_temperature,
        max_tokens=config.extract_max_tokens,
        print_llm_io=print_llm_io,
        parse_fn=parse_pairs,
    )
    if not pairs:
        return []
    pairs = pairs[:2]
    refined = chat_with_retry(
        client,
        config=config,
        prompt=fill_prompt_template(
            prompts["refine"], pairs_json=json.dumps(pairs, ensure_ascii=False)
        ),
        prompt_name="refine",
        temperature=config.refine_temperature,
        max_tokens=config.refine_max_tokens,
        print_llm_io=print_llm_io,
        parse_fn=parse_pairs,
    )
    return refined


def run_pipeline(config: EqualConfig, *, print_llm_io: bool = False) -> int:
    setup_logging(config)
    logger.info("EQUAL quick run starting model=%s", config.model)

    documents = load_documents(config.documents)
    reference = load_reference(config.reference)
    logger.info("loaded documents=%d reference=%d", len(documents), len(reference))

    prompts = {
        "extract": load_text_prompt(config.prompt_extract_path),
        "refine": load_text_prompt(config.prompt_refine_path),
    }
    client = make_client()
    stats = Stats()

    space = TfidfSpace([d["text"] for d in documents] + [r["text"] for r in reference])
    ref_vecs = [space.vectorize(r["text"]) for r in reference]
    doc_vecs = [space.vectorize(d["text"]) for d in documents]

    # Warm-up: extract from first warmup_docs and blend embeddings (CL stand-in).
    warmup_n = min(config.warmup_docs, len(documents))
    logger.info("stage warm-up extract docs=%d", warmup_n)
    for i in range(warmup_n):
        doc = documents[i]
        try:
            pairs = extract_and_refine(
                client=client,
                config=config,
                prompts=prompts,
                document=doc,
                print_llm_io=print_llm_io,
            )
        except Exception as exc:  # noqa: BLE001
            stats.generation_failures += 1
            append_jsonl(
                config.rejected_output,
                {
                    "stage": "warmup",
                    "reason": "extract_failed",
                    "source_doc_id": doc["id"],
                    "error": str(exc),
                },
            )
            continue
        stats.warmup_docs += 1
        if not pairs:
            stats.empty_extracts += 1
            append_jsonl(
                config.rejected_output,
                {"stage": "warmup", "reason": "empty_pairs", "source_doc_id": doc["id"]},
            )
            continue
        qa_vecs = [space.vectorize(f"Q: {p['question']}\nA: {p['answer']}") for p in pairs]
        blended = average_vectors([doc_vecs[i], average_vectors(qa_vecs)])
        if blended:
            doc_vecs[i] = blended
        for pair in pairs:
            record = {
                "id": f"warmup_{doc['id']}_{stats.kept_pairs}",
                "source_doc_id": doc["id"],
                "cluster_id": -1,
                "question": pair["question"],
                "answer": pair["answer"],
                "stage": "warmup",
            }
            append_jsonl(config.qa_output, record)
            stats.kept_pairs += 1
            stats.extracted_pairs += 1
        logger.info("warmup %s pairs=%d", doc["id"], len(pairs))

    n_clusters = min(config.n_clusters, len(documents))
    assigns = kmeans(doc_vecs, n_clusters, seed=0)
    clusters = build_clusters(assigns, n_clusters)
    logger.info(
        "stage cluster n=%d sizes=%s",
        len(clusters),
        [len(c.doc_indices) for c in clusters],
    )

    budget_docs = max(1, math.ceil(config.extract_ratio * len(documents)))
    # Also cap by max_pairs for quick run.
    total_pulls = 0
    logger.info("stage MAB loop budget_docs=%d max_pairs=%d", budget_docs, config.max_pairs)
    processed_docs = 0

    # Prefer running MAB pulls even if warm-up already produced pairs.
    min_pulls = 1
    while (
        (stats.pulls < min_pulls or processed_docs < budget_docs)
        and stats.kept_pairs < config.max_pairs
        and any(c.remaining for c in clusters)
    ):
        cluster = select_cluster(clusters, total_pulls)
        batch_idx: list[int] = []
        for _ in range(min(config.docs_per_pull, len(cluster.remaining))):
            batch_idx.append(cluster.remaining.pop(0))
        logger.info(
            "pull cluster=%d docs=%s remaining=%d",
            cluster.cluster_id,
            [documents[i]["id"] for i in batch_idx],
            len(cluster.remaining),
        )
        new_pairs: list[dict[str, str]] = []
        for idx in batch_idx:
            doc = documents[idx]
            # skip if already used in warmup to avoid duplicates in quick run
            if idx < warmup_n:
                logger.info("skip already warm-started doc %s", doc["id"])
                processed_docs += 1
                continue
            try:
                pairs = extract_and_refine(
                    client=client,
                    config=config,
                    prompts=prompts,
                    document=doc,
                    print_llm_io=print_llm_io,
                )
            except Exception as exc:  # noqa: BLE001
                stats.generation_failures += 1
                append_jsonl(
                    config.rejected_output,
                    {
                        "stage": "mab_extract",
                        "reason": "extract_failed",
                        "source_doc_id": doc["id"],
                        "cluster_id": cluster.cluster_id,
                        "error": str(exc),
                    },
                )
                processed_docs += 1
                continue
            processed_docs += 1
            if not pairs:
                stats.empty_extracts += 1
                append_jsonl(
                    config.rejected_output,
                    {
                        "stage": "mab_extract",
                        "reason": "empty_pairs",
                        "source_doc_id": doc["id"],
                        "cluster_id": cluster.cluster_id,
                    },
                )
                continue
            new_pairs.extend(pairs)
            for pair in pairs:
                record = {
                    "id": f"mab_{doc['id']}_{stats.kept_pairs}",
                    "source_doc_id": doc["id"],
                    "cluster_id": cluster.cluster_id,
                    "question": pair["question"],
                    "answer": pair["answer"],
                    "stage": "mab",
                    "model": config.model,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                }
                append_jsonl(config.qa_output, record)
                stats.kept_pairs += 1
                stats.extracted_pairs += 1
                if stats.kept_pairs >= config.max_pairs:
                    break
            if stats.kept_pairs >= config.max_pairs:
                break

        for pair in new_pairs:
            cluster.qa_vectors.append(
                space.vectorize(f"Q: {pair['question']}\nA: {pair['answer']}")
            )
        if cluster.qa_vectors:
            cluster.ot_hat = ot_similarity(cluster.qa_vectors, ref_vecs)
        cluster.pulls += 1
        total_pulls += 1
        stats.pulls += 1
        logger.info(
            "updated cluster=%d pulls=%d ot_hat=%.3f kept=%d",
            cluster.cluster_id,
            cluster.pulls,
            cluster.ot_hat,
            stats.kept_pairs,
        )

    logger.info(
        "done kept=%d extracted=%d warmup=%d pulls=%d empty=%d gen_fail=%d",
        stats.kept_pairs,
        stats.extracted_pairs,
        stats.warmup_docs,
        stats.pulls,
        stats.empty_extracts,
        stats.generation_failures,
    )
    if stats.kept_pairs == 0:
        return 1
    if stats.generation_failures > 0 and stats.kept_pairs == 0:
        return 1
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EQUAL data pipeline (quick run)")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = load_config(args.config.resolve())
        config = bind_run_output_dir(config)
        return run_pipeline(config, print_llm_io=args.print_llm_io)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
