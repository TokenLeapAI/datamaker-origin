#!/usr/bin/env python3
"""SynTrans translation + SynRank quality filtering for multilingual pretraining text."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.ranker import SynRanker, truncate_tokens
from common_lib.llm import make_client

logger = logging.getLogger(__name__)
_ATTEMPTS = 2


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


def chat(client, *, prompt, name, model, temperature, max_tokens, reasoning, print_llm_io) -> str:
    last = None
    extra_body = {"reasoning": {"effort": str(reasoning)}} if reasoning else None
    for attempt in range(1, _ATTEMPTS + 1):
        if print_llm_io:
            logger.info("=== %s PROMPT BEGIN ===\n%s\n=== %s PROMPT END ===", name.upper(), prompt, name.upper())
        try:
            kwargs = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if extra_body:
                kwargs["extra_body"] = extra_body
            resp = client.chat.completions.create(**kwargs)
            raw = (resp.choices[0].message.content or "") if resp.choices else ""
        except Exception as exc:  # noqa: BLE001
            last = exc
            logger.warning("%s fail %d: %s", name, attempt, exc)
            continue
        if not isinstance(raw, str):
            raw = str(raw)
        if print_llm_io:
            logger.info("=== %s RESPONSE BEGIN ===\n%s\n=== %s RESPONSE END ===", name.upper(), raw, name.upper())
        return raw.strip()
    raise RuntimeError(f"{name}: {last}")


def score_docs(ranker: SynRanker, docs: list[dict], max_tokens: int) -> list[dict]:
    texts = [truncate_tokens(doc["text"], max_tokens) for doc in docs]
    scores = ranker.score(texts)
    rows = []
    for doc, score, trunc in zip(docs, scores, texts):
        rows.append({**doc, "trunc": trunc, "score": score})
    rows.sort(key=lambda row: row["score"], reverse=True)
    for i, row in enumerate(rows, start=1):
        row["rank"] = i
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    args = parser.parse_args()
    config = load_config(Path(args.config))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    config = bind_run_output_dir(config, run_dir)
    setup_logging(config)
    client = make_client()

    logger.info("=== Stage 1: Load ===")
    english = load_jsonl(config.english)
    noisy = load_jsonl(config.noisy)
    write_jsonl(run_dir / "loaded_english.jsonl", english)
    write_jsonl(run_dir / "loaded_noisy.jsonl", noisy)
    logger.info("english=%d noisy=%d", len(english), len(noisy))

    logger.info("=== Stage 2: SynTrans ===")
    tmpl = load_text_prompt(config.project_root, "translate")
    translated = []
    for doc in english:
        prompt = fill(tmpl, TARGET_LANG=config.target_lang, TEXT=doc["text"])
        text = chat(
            client,
            prompt=prompt,
            name=f"translate_{doc['id']}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        rec = {
            "id": f"syntrans_{doc['id']}",
            "source_id": doc["id"],
            "lang": config.target_lang,
            "text": text,
            "source": "syntrans",
            "model": config.model,
        }
        translated.append(rec)
        logger.info("translated %s chars=%d", doc["id"], len(text))
    write_jsonl(run_dir / "syntrans.jsonl", translated)

    logger.info("=== Stage 3: Classifier training set ===")
    train0 = []
    for doc in translated:
        train0.append({"id": doc["id"], "text": truncate_tokens(doc["text"], config.max_tokens_doc), "label": 1, "split": "positive"})
    for doc in noisy:
        train0.append({"id": doc["id"], "text": truncate_tokens(doc["text"], config.max_tokens_doc), "label": 0, "split": "negative"})
    write_jsonl(run_dir / "train_round0.jsonl", train0)
    logger.info("round0 train=%d pos=%d neg=%d", len(train0), sum(r["label"] == 1 for r in train0), sum(r["label"] == 0 for r in train0))

    logger.info("=== Stage 4: Train round 0 ===")
    ranker = SynRanker(ngram_max=config.ngram_max)
    ranker.fit([r["text"] for r in train0], [r["label"] for r in train0])
    scores0 = score_docs(ranker, noisy, config.max_tokens_doc)
    write_jsonl(run_dir / "scores_round0.jsonl", scores0)
    for row in scores0:
        logger.info("round0 %s score=%.4f rank=%d", row["id"], row["score"], row["rank"])

    logger.info("=== Stage 5: Iterative refinement ===")
    promote = scores0[: config.promote_k]
    write_jsonl(run_dir / "promoted.jsonl", promote)
    pos_ids = {doc["id"] for doc in translated} | {row["id"] for row in promote}
    train1 = []
    for doc in translated:
        train1.append({"id": doc["id"], "text": truncate_tokens(doc["text"], config.max_tokens_doc), "label": 1, "split": "positive_syn"})
    for row in promote:
        train1.append({"id": row["id"], "text": row["trunc"], "label": 1, "split": "positive_real"})
        logger.info("promote %s score=%.4f", row["id"], row["score"])
    for doc in noisy:
        if doc["id"] in pos_ids:
            continue
        train1.append({"id": doc["id"], "text": truncate_tokens(doc["text"], config.max_tokens_doc), "label": 0, "split": "negative"})
    write_jsonl(run_dir / "train_round1.jsonl", train1)
    ranker1 = SynRanker(ngram_max=config.ngram_max)
    ranker1.fit([r["text"] for r in train1], [r["label"] for r in train1])
    scores1 = score_docs(ranker1, noisy, config.max_tokens_doc)
    write_jsonl(run_dir / "scores_round1.jsonl", scores1)
    for row in scores1:
        logger.info("round1 %s score=%.4f rank=%d", row["id"], row["score"], row["rank"])

    logger.info("=== Stage 6: Rank and filter ===")
    keep_n = max(1, int(round(len(scores1) * config.keep_fraction)))
    ranked = scores1
    kept = ranked[:keep_n]
    write_jsonl(run_dir / "ranked.jsonl", ranked)
    final = []
    for row in kept:
        final.append({
            "id": row["id"],
            "text": row["text"],
            "lang": row.get("lang"),
            "score": row["score"],
            "rank": row["rank"],
            "source": "synrank",
        })
        logger.info("keep %s score=%.4f", row["id"], row["score"])
    write_jsonl(run_dir / "final.jsonl", final)
    write_jsonl(run_dir / "syntrans_final.jsonl", translated)
    write_json(run_dir / "run_summary.json", {
        "english": len(english),
        "noisy": len(noisy),
        "syntrans": len(translated),
        "promoted": [row["id"] for row in promote],
        "kept": [row["id"] for row in kept],
        "keep_n": keep_n,
        "model": config.model,
        "target_lang": config.target_lang,
    })
    logger.info("final=%d run_dir=%s", len(final), run_dir)
    return 0 if final and translated else 1


if __name__ == "__main__":
    raise SystemExit(main())
