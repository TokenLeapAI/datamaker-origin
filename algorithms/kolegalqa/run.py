#!/usr/bin/env python3
"""KoLegalQA: curate multi-source Korean legal consultations into QA pairs."""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.annotate import clause_summaries, extract_statutes, format_prompt
from lib.clean import (
    FOOTER,
    infer_hierarchy,
    map_category,
    normalize_unicode,
    parse_moleg,
    strip_html,
)
from lib.config import bind_run_output_dir, load_config
from lib.io_utils import load_jsonl, write_json, write_jsonl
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


def preprocess_record(record: dict) -> dict:
    source = record.get("source")
    if source == "MOLEG":
        parsed = parse_moleg(strip_html(str(record.get("content") or "")))
        question = parsed.get("question") or strip_html(str(record.get("question") or ""))
        answer = parsed.get("answer") or strip_html(str(record.get("answer") or ""))
        reason = parsed.get("reason") or strip_html(str(record.get("reason") or ""))
        if reason:
            answer = (answer + "\n" + reason).strip()
        original = record.get("original_category") or "민원"
        category = map_category(source, original, str(record.get("category") or "-"))
    elif source == "EFPL":
        question = strip_html(str(record.get("title") or record.get("question") or ""))
        answer = strip_html(str(record.get("content") or record.get("answer") or ""))
        answer = FOOTER.sub("", answer)
        original = str(record.get("original_category") or "")
        category = map_category(source, original, str(record.get("category") or ""))
        answer = infer_hierarchy(answer)
    else:
        question = strip_html(str(record.get("question") or ""))
        answer = strip_html(str(record.get("answer") or ""))
        answer = FOOTER.sub("", answer)
        original = str(record.get("original_category") or "")
        category = map_category(source or "KLAC", original, str(record.get("category") or ""))
    question = normalize_unicode(question)
    answer = normalize_unicode(answer)
    return {
        "record_id": record.get("record_id"),
        "source": source,
        "question": question.strip(),
        "answer": answer.strip(),
        "original_category": original if source != "MOLEG" else (record.get("original_category") or "민원"),
        "category": category,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    stamp = __import__("datetime").datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    bind_run_output_dir(config, run_dir)
    setup_logging(config)
    _ = make_client()
    if args.print_llm_io:
        logger.info("print-llm-io enabled; this curation path makes no LLM calls")

    logger.info("=== Stage 1: Load records ===")
    records = load_jsonl(config.records)
    write_jsonl(run_dir / "loaded_records.jsonl", records)
    logger.info("loaded=%d", len(records))

    logger.info("=== Stage 2: Source-specific preprocess ===")
    preprocessed = []
    decisions = []
    for record in records:
        item = preprocess_record(record)
        keep = bool(item["question"] and item["answer"] and len(item["answer"]) >= config.min_answer_chars)
        reason = "keep" if keep else "empty_or_short_qa"
        decisions.append({"record_id": item["record_id"], "keep": keep, "reason": reason, "source": item["source"]})
        logger.info("preproc %s source=%s keep=%s q=%s", item["record_id"], item["source"], keep, item["question"][:60])
        if keep:
            preprocessed.append(item)
    write_jsonl(run_dir / "preprocessed.jsonl", preprocessed)
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)
    logger.info("kept=%d dropped=%d", len(preprocessed), len(records) - len(preprocessed))

    logger.info("=== Stage 3: Statute and clause annotation ===")
    annotated = []
    for item in preprocessed:
        statutes = extract_statutes(item["answer"] + " " + item["question"])
        summaries = clause_summaries(item["answer"], statutes)
        row = {**item, "statutes": statutes, "clause_summaries": summaries}
        annotated.append(row)
        logger.info("annotate %s statutes=%d", item["record_id"], len(statutes))
    write_jsonl(run_dir / "annotated.jsonl", annotated)

    logger.info("=== Stage 4: Dedup and split ===")
    seen = set()
    deduped = []
    for item in annotated:
        key = item["question"]
        if key in seen:
            logger.info("dedup drop %s question=%s", item["record_id"], key[:60])
            continue
        seen.add(key)
        deduped.append(item)
    rng = random.Random(config.seed)
    order = list(deduped)
    rng.shuffle(order)
    n_train = max(1, int(round(len(order) * config.train_ratio))) if order else 0
    if n_train >= len(order) and len(order) > 1:
        n_train = len(order) - 1
    train, eval_rows = order[:n_train], order[n_train:]
    final = []
    for split_name, rows in (("train", train), ("eval", eval_rows)):
        for item in rows:
            final.append(
                {
                    "id": item["record_id"],
                    "source": item["source"],
                    "question": item["question"],
                    "answer": item["answer"],
                    "category": item["category"],
                    "statutes": item["statutes"],
                    "clause_summaries": item["clause_summaries"],
                    "split": split_name,
                    "prompt": format_prompt(item["question"], item["category"]),
                }
            )
    write_jsonl(run_dir / "deduped.jsonl", deduped)
    write_jsonl(run_dir / "train.jsonl", [row for row in final if row["split"] == "train"])
    write_jsonl(run_dir / "eval.jsonl", [row for row in final if row["split"] == "eval"])
    write_jsonl(run_dir / "final.jsonl", final)
    write_json(
        run_dir / "run_summary.json",
        {
            "loaded": len(records),
            "preprocessed": len(preprocessed),
            "deduped": len(deduped),
            "train": len(train),
            "eval": len(eval_rows),
            "final": len(final),
            "artifacts": [
                "loaded_records.jsonl",
                "preprocessed.jsonl",
                "filter_decisions.jsonl",
                "annotated.jsonl",
                "deduped.jsonl",
                "train.jsonl",
                "eval.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d train=%d eval=%d run_dir=%s", len(final), len(train), len(eval_rows), run_dir)
    if not final:
        raise RuntimeError("no curated QA pairs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
