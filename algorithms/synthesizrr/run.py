#!/usr/bin/env python3
"""SynthesizRR: retrieval-augmented dataset synthesis (minimal quick run)."""

from __future__ import annotations

import argparse
import logging
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI

from lib.config import SynthesizRRConfig, bind_run_output_dir, load_config
from lib.io_utils import (
    append_jsonl,
    load_corpus_jsonl,
    load_done_synth_keys,
    load_seed_examples,
    load_text_prompt,
    write_jsonl,
)
from lib.llm_utils import chat, make_client, preview_text
from lib.logging_utils import setup_logging
from lib.parse import parse_synthetic_text
from lib.retricl import (
    RetrICLExample,
    SynthesisJob,
    build_retricl_examples,
    build_synthesis_jobs,
    build_task_inversion_prompt,
    sample_shots,
)
from lib.retrieve import (
    TfidfRetriever,
    filter_by_similarity,
    truncate_tokens,
)

logger = logging.getLogger(__name__)
_log_lock = threading.Lock()
_write_lock = threading.Lock()

MINIMUM_SYNTH_KEYS = (
    "id",
    "text",
    "label",
    "seed_id",
    "corpus_id",
    "retrieval_score",
    "retrieval_rank",
)
EXTRA_SYNTH_KEYS = ("model", "generated_at", "seed_text", "retrieved_text", "num_shots")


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
            if key in record and key not in projected:
                projected[key] = record[key]
    return projected


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_item(index: int, total: int, message: str, *args) -> None:
    with _log_lock:
        logger.info("[%d/%d] " + message, index, total, *args)


def validate_labels(seeds: list[dict], verbalizer: dict[str, str]) -> None:
    missing = sorted({s["label"] for s in seeds} - set(verbalizer))
    if missing:
        raise ValueError(
            "Seed labels missing from label_verbalizer: "
            + ", ".join(missing)
        )


def stage_content_sourcing(
    seeds: list[dict],
    corpus: list[dict],
    config: SynthesizRRConfig,
) -> tuple[list[dict], list[RetrICLExample], list[SynthesisJob]]:
    logger.info("=== Stage: content sourcing (retrieval) ===")
    # Truncate corpus docs to r_max before indexing (paper max document length).
    truncated_corpus = [
        {
            "id": doc["id"],
            "text": truncate_tokens(doc["text"], max_tokens=config.max_doc_tokens),
        }
        for doc in corpus
    ]
    retriever = TfidfRetriever(truncated_corpus)
    retrieval_rows: list[dict] = []
    retricl_pool: list[RetrICLExample] = []
    jobs: list[SynthesisJob] = []

    for seed in seeds:
        label = seed["label"]
        if label not in config.label_verbalizer:
            raise ValueError(f"No verbalizer for label '{label}'")
        verbalization = config.label_verbalizer[label]
        retrieved = retriever.retrieve(seed["text"], top_k=config.retrieval_top_k)
        filtered = filter_by_similarity(
            retrieved,
            sim_min=config.sim_min,
            sim_max=config.sim_max,
            expansion_factor=config.expansion_factor,
        )
        logger.info(
            "Seed %s label=%s retrieved=%d kept=%d top_score=%.3f",
            seed["id"],
            label,
            len(retrieved),
            len(filtered),
            retrieved[0].score if retrieved else 0.0,
        )
        for doc in retrieved:
            retrieval_rows.append(
                {
                    "seed_id": seed["id"],
                    "seed_text": seed["text"],
                    "label": label,
                    "corpus_id": doc.corpus_id,
                    "retrieved_text": doc.text,
                    "rank": doc.rank,
                    "score": round(doc.score, 6),
                    "kept_for_synthesis": any(
                        d.corpus_id == doc.corpus_id for d in filtered
                    ),
                }
            )
        if not filtered:
            logger.warning(
                "No documents passed similarity filter for seed %s; skipping",
                seed["id"],
            )
            continue
        retricl_pool.extend(
            build_retricl_examples(
                seed_id=seed["id"],
                seed_text=seed["text"],
                label=label,
                filtered=filtered,
            )
        )
        jobs.extend(
            build_synthesis_jobs(
                seed_id=seed["id"],
                seed_text=seed["text"],
                label=label,
                label_verbalization=verbalization,
                filtered=filtered,
            )
        )

    write_jsonl(config.retrieval_output, retrieval_rows)
    write_jsonl(
        config.retricl_output,
        [
            {
                "seed_id": ex.seed_id,
                "seed_text": ex.seed_text,
                "label": ex.label,
                "corpus_id": ex.corpus_id,
                "retrieved_text": ex.retrieved_text,
                "score": round(ex.score, 6),
                "rank": ex.rank,
            }
            for ex in retricl_pool
        ],
    )
    logger.info(
        "Retrieval rows=%d RetrICL examples=%d synthesis jobs=%d",
        len(retrieval_rows),
        len(retricl_pool),
        len(jobs),
    )
    return retrieval_rows, retricl_pool, jobs


def invert_one(
    job: SynthesisJob,
    *,
    index: int,
    total: int,
    config: SynthesizRRConfig,
    client: OpenAI,
    icl_template: str,
    task_template: str,
    retricl_pool: list[RetrICLExample],
    rng: random.Random,
    print_llm_io: bool,
) -> tuple[dict | None, str | None]:
    shots = sample_shots(
        retricl_pool,
        job=job,
        num_shots=config.num_shots,
        rng=rng,
    )
    prompt = build_task_inversion_prompt(
        job=job,
        shots=shots,
        icl_template=icl_template,
        task_template=task_template,
        label_verbalizer=config.label_verbalizer,
    )
    log_item(
        index,
        total,
        "invert seed=%s corpus=%s label=%s shots=%d score=%.3f",
        job.seed_id,
        job.corpus_id,
        job.label,
        len(shots),
        job.score,
    )
    try:
        result = chat(
            client,
            model=config.model,
            temperature=config.temperature,
            top_p=config.top_p,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            prompt=prompt,
            prompt_name="task_inversion",
            print_llm_io=print_llm_io,
        )
    except Exception as exc:  # noqa: BLE001 — per-record failure
        log_item(index, total, "LLM error: %s", exc)
        return None, f"llm_error:{exc}"

    parsed = parse_synthetic_text(
        result.content,
        rejection_phrase=config.rejection_phrase,
    )
    if parsed is None:
        log_item(index, total, "parse/reject failed preview=%r", preview_text(result.content))
        return None, "parse_or_reject"

    record = {
        "id": f"{job.seed_id}__{job.corpus_id}",
        "text": parsed,
        "label": job.label,
        "seed_id": job.seed_id,
        "corpus_id": job.corpus_id,
        "retrieval_score": round(job.score, 6),
        "retrieval_rank": job.rank,
        "seed_text": job.seed_text,
        "retrieved_text": job.retrieved_text,
        "num_shots": len(shots),
        "model": config.model,
        "generated_at": utc_now(),
    }
    log_item(index, total, "ok synth=%r", preview_text(parsed))
    return record, None


def stage_task_inversion(
    jobs: list[SynthesisJob],
    *,
    config: SynthesizRRConfig,
    client: OpenAI,
    retricl_pool: list[RetrICLExample],
    rng: random.Random,
    include_extra_fields: bool,
    print_llm_io: bool,
) -> tuple[int, int]:
    logger.info("=== Stage: task inversion (context refinement) ===")
    icl_template = load_text_prompt(config.prompt_icl_example_path)
    task_template = load_text_prompt(config.prompt_task_inversion_path)
    done = load_done_synth_keys(config.synth_output)
    logger.info("Existing synth keys: %d", len(done))

    pending: list[tuple[int, SynthesisJob]] = []
    for idx, job in enumerate(jobs):
        key = (job.seed_id, job.corpus_id)
        if key in done:
            logger.info(
                "[%d/%d] skip existing seed=%s corpus=%s",
                idx + 1,
                len(jobs),
                job.seed_id,
                job.corpus_id,
            )
            continue
        pending.append((idx, job))

    if not pending:
        logger.info("No pending synthesis jobs")
        return 0, 0

    successes = 0
    failures = 0

    def _worker(
        idx: int, job: SynthesisJob, worker_rng: random.Random
    ) -> tuple[int, dict | None, str | None]:
        record, reason = invert_one(
            job,
            index=idx + 1,
            total=len(jobs),
            config=config,
            client=client,
            icl_template=icl_template,
            task_template=task_template,
            retricl_pool=retricl_pool,
            rng=worker_rng,
            print_llm_io=print_llm_io,
        )
        return idx, record, reason

    results: list[tuple[int, dict | None, str | None]] = []
    if config.workers == 1 or len(pending) == 1:
        for idx, job in pending:
            worker_rng = random.Random(rng.random())
            results.append(_worker(idx, job, worker_rng))
    else:
        with ThreadPoolExecutor(max_workers=config.workers) as executor:
            futures = []
            for idx, job in pending:
                worker_rng = random.Random(rng.random())
                futures.append(executor.submit(_worker, idx, job, worker_rng))
            for future in as_completed(futures):
                results.append(future.result())

    for idx, record, reason in sorted(results, key=lambda row: row[0]):
        if record is None:
            failures += 1
            logger.debug("Job failure detail: %s", reason)
            continue
        projected = project_record(
            record,
            MINIMUM_SYNTH_KEYS,
            EXTRA_SYNTH_KEYS,
            include_extra=include_extra_fields,
        )
        key = (record["seed_id"], record["corpus_id"])
        with _write_lock:
            if key in done:
                continue
            append_jsonl(config.synth_output, projected)
            done.add(key)
        successes += 1

    logger.info(
        "Task inversion complete: successes=%d failures=%d output=%s",
        successes,
        failures,
        config.synth_output,
    )
    return successes, failures


def run_pipeline(
    config: SynthesizRRConfig,
    *,
    include_extra_fields: bool,
    print_llm_io: bool,
) -> int:
    config = bind_run_output_dir(config)
    file_log_path = setup_logging(config.run_log)
    logger.info("Run directory: %s", config.output_dir)
    logger.info("Run log file: %s", file_log_path)

    seeds = load_seed_examples(config.seed_data)
    corpus = load_corpus_jsonl(config.corpus)
    validate_labels(seeds, config.label_verbalizer)
    logger.info("Loaded %d seeds and %d corpus docs", len(seeds), len(corpus))
    for i, seed in enumerate(seeds, start=1):
        logger.info(
            "Seed [%d/%d] id=%s label=%s %r",
            i,
            len(seeds),
            seed["id"],
            seed["label"],
            preview_text(seed["text"]),
        )

    if config.random_seed is None:
        resolved_seed = random.SystemRandom().randint(0, 2**31 - 1)
        logger.info("RNG seed (auto-generated): %d", resolved_seed)
    else:
        resolved_seed = config.random_seed
        logger.info("RNG seed: %d", resolved_seed)
    rng = random.Random(resolved_seed)

    _, retricl_pool, jobs = stage_content_sourcing(seeds, corpus, config)
    if not jobs:
        logger.error("No synthesis jobs after retrieval/filtering")
        return 1

    logger.info("=== Stage: RetrICL set ready (%d examples) ===", len(retricl_pool))
    client = make_client()
    successes, failures = stage_task_inversion(
        jobs,
        config=config,
        client=client,
        retricl_pool=retricl_pool,
        rng=rng,
        include_extra_fields=include_extra_fields,
        print_llm_io=print_llm_io,
    )

    logger.info("=== Stage: complete ===")
    if successes == 0 and failures > 0:
        logger.error("All task-inversion attempts failed")
        return 1
    if successes == 0 and failures == 0:
        logger.info("Nothing new to write (resume complete)")
        return 0
    if failures > 0:
        logger.warning("Completed with some task-inversion failures")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file")
    parser.add_argument(
        "--include-extra-fields",
        action="store_true",
        help="Include provenance fields in synthetic JSONL",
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
