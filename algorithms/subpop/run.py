#!/usr/bin/env python3
"""SubPOP: survey-question curation and subpopulation distribution export."""

from __future__ import annotations

import argparse
import logging
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.curate import aggregate, export_row, filter_question, mcq, parse_refined, semantic_dedup
from lib.io_utils import fill, load_jsonl, load_prompt, write_json, write_jsonl
from common_lib.llm import make_client

logger = logging.getLogger(__name__)


def setup_logging(config) -> None:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(console)
    file_handler = logging.FileHandler(config.run_log, "w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(file_handler)


def chat(client, prompt, model, temperature, max_tokens, reasoning, print_llm_io, name):
    last = None
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body={"reasoning": {"effort": "none"}},
            )
            raw = (resp.choices[0].message.content or "") if resp.choices else ""
        except Exception as exc:  # noqa: BLE001
            last = exc
            logger.warning("%s fail %d: %s", name, attempt, exc)
            continue
        if not isinstance(raw, str):
            raw = str(raw)
        if not raw.strip() and getattr(resp, "reasoning", None):
            raw = str(resp.reasoning)
        if print_llm_io:
            print(f"=== LLM {name} prompt ===\n{prompt}\n=== LLM {name} response ===\n{raw}\n")
            logger.debug("LLM %s prompt:\n%s", name, prompt)
            logger.debug("LLM %s response:\n%s", name, raw)
        return raw
    raise RuntimeError(f"{name} failed: {last}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    random.seed(config.seed)
    stamp = datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S")
    run_dir = config.output_dir / stamp
    bind_run_output_dir(config, run_dir)
    setup_logging(config)
    client = make_client()
    refine_prompt = load_prompt(_PROJECT, "refine.txt")

    logger.info("=== Stage 1: Load ===")
    questions = load_jsonl(config.questions)
    respondents = load_jsonl(config.respondents)
    write_jsonl(run_dir / "loaded_questions.jsonl", questions)
    write_jsonl(run_dir / "loaded_respondents.jsonl", respondents)
    logger.info("loaded questions=%d respondents=%d", len(questions), len(respondents))

    logger.info("=== Stage 2: Filter ===")
    decisions = []
    kept = []
    for question in questions:
        ok, reason = filter_question(question, config.max_options)
        decisions.append({"qkey": question["qkey"], "keep": ok, "reason": reason})
        if ok:
            kept.append(question)
        logger.info("filter %s keep=%s reason=%s", question["qkey"], ok, reason)
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)
    write_jsonl(run_dir / "kept_questions.jsonl", kept)
    logger.info("kept=%d dropped=%d", len(kept), len(questions) - len(kept))

    logger.info("=== Stage 3: Refine ===")
    refined = []
    for question in kept:
        block = mcq(question["question"], question["options"]).replace("\nAnswer with the option letter only.", "")
        prompt = fill(refine_prompt, question_block=block)
        raw = chat(
            client,
            prompt,
            config.model,
            config.temperature,
            config.max_tokens,
            config.reasoning,
            args.print_llm_io,
            f"refine:{question['qkey']}",
        )
        item = dict(question)
        item["refined_question"] = parse_refined(raw, question["question"])
        item["refine_raw"] = raw
        refined.append(item)
        logger.info("refined %s -> %s", question["qkey"], item["refined_question"][:80])
    write_jsonl(run_dir / "refined_questions.jsonl", refined)

    logger.info("=== Stage 4: Aggregate ===")
    distributions = []
    for question in refined:
        distributions.extend(aggregate(question, respondents, config.attributes))
    write_jsonl(run_dir / "distributions.jsonl", distributions)
    logger.info("distribution rows=%d", len(distributions))

    logger.info("=== Stage 5: Dedup and split ===")
    texts = [item.get("refined_question") or item["question"] for item in refined]
    vectors = None
    try:
        resp = client.embeddings.create(model=config.embed_model, input=texts)
        vectors = [item.embedding for item in resp.data]
        logger.info("embedded %d questions with %s", len(vectors), config.embed_model)
    except Exception as exc:  # noqa: BLE001
        logger.warning("embedding failed, falling back to bag-of-words: %s", exc)
    unique, dedup_decisions = semantic_dedup(refined, config.dedup_threshold, vectors)
    write_jsonl(run_dir / "dedup_decisions.jsonl", dedup_decisions)
    keep_keys = {item["qkey"] for item in unique}
    split_rows = []
    for row in distributions:
        if row["qkey"] not in keep_keys:
            continue
        split = "eval" if row["survey"] == "GSS" else "train"
        split_rows.append({**row, "split": split})
    write_jsonl(run_dir / "split.jsonl", split_rows)
    logger.info("unique questions=%d split rows=%d", len(unique), len(split_rows))

    logger.info("=== Stage 6: Export ===")
    final = [export_row(row, row["split"]) for row in split_rows]
    write_jsonl(run_dir / "final.jsonl", final)
    summary = {
        "loaded_questions": len(questions),
        "kept_questions": len(kept),
        "unique_questions": len(unique),
        "final": len(final),
        "train": sum(1 for row in final if row["split"] == "train"),
        "eval": sum(1 for row in final if row["split"] == "eval"),
        "model": config.model,
        "artifacts": [
            "loaded_questions.jsonl",
            "loaded_respondents.jsonl",
            "filter_decisions.jsonl",
            "kept_questions.jsonl",
            "refined_questions.jsonl",
            "distributions.jsonl",
            "dedup_decisions.jsonl",
            "split.jsonl",
            "final.jsonl",
        ],
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("final=%d train=%d eval=%d", summary["final"], summary["train"], summary["eval"])


if __name__ == "__main__":
    main()
