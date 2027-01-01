#!/usr/bin/env python3
"""Data-constrained synthetic clinical NER corpus generation (fictional fixtures only)."""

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

from lib.annotate import (
    annotate_gazetteer,
    chunk_words,
    entity_counts,
    gazetteer_from_gold,
    lexical_diversity,
    merge_entities,
    ngram_recall,
    parse_llm_entities,
    tokenize,
)
from lib.config import bind_run_output_dir, load_config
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

    def ask(prompt, name):
        return chat(
            client,
            prompt,
            config.model,
            config.temperature,
            config.max_tokens,
            config.reasoning,
            args.print_llm_io,
            name,
        )

    logger.info("=== Stage 1: Load gold ===")
    gold = load_jsonl(config.gold)
    write_jsonl(run_dir / "loaded_gold.jsonl", gold)
    logger.info("gold=%d", len(gold))

    logger.info("=== Stage 2: Seeds ===")
    seeds = []
    for row in gold:
        if row.get("split") != "val":
            continue
        words = tokenize(row["text"])[:3]
        seeds.append({"id": row["id"], "seed": " ".join(words), "source_text": row["text"]})
    write_jsonl(run_dir / "seeds.jsonl", seeds)
    logger.info("seeds=%d", len(seeds))

    logger.info("=== Stage 3: Synthesize ===")
    style = next(row["text"] for row in gold if row.get("split") == "train")
    gen_prompt = load_prompt(_PROJECT, "generate.txt")
    raw_rows = []
    for seed in seeds:
        for sample_idx in range(config.samples_per_seed):
            raw = ask(fill(gen_prompt, style=style, seed=seed["seed"]), f"gen:{seed['id']}:{sample_idx}").strip()
            text = raw if raw.startswith(seed["seed"]) else f"{seed['seed']} {raw}".strip()
            raw_rows.append({"id": f"s{len(raw_rows)+1}", "seed_id": seed["id"], "seed": seed["seed"], "text": text})
            logger.info("synth %s tokens=%d", raw_rows[-1]["id"], len(tokenize(text)))
    write_jsonl(run_dir / "synth_raw.jsonl", raw_rows)

    logger.info("=== Stage 4: Length filter ===")
    filtered = []
    decisions = []
    for row in raw_rows:
        n_tok = len(tokenize(row["text"]))
        keep = n_tok >= config.min_tokens
        decisions.append({"id": row["id"], "tokens": n_tok, "keep": keep})
        if keep:
            filtered.append(row)
        logger.info("filter %s tokens=%d keep=%s", row["id"], n_tok, keep)
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)
    write_jsonl(run_dir / "synth_filtered.jsonl", filtered)

    logger.info("=== Stage 5: Chunk ===")
    chunks = []
    for row in filtered:
        for idx, chunk in enumerate(chunk_words(row["text"], config.chunk_words)):
            chunks.append({"id": f"{row['id']}_c{idx}", "parent_id": row["id"], "text": chunk, "seed": row["seed"]})
    write_jsonl(run_dir / "chunks.jsonl", chunks)
    logger.info("chunks=%d", len(chunks))

    logger.info("=== Stage 6: Annotate ===")
    gazetteer = gazetteer_from_gold(gold)
    write_json(run_dir / "gazetteer.json", gazetteer)
    annotate_prompt = load_prompt(_PROJECT, "annotate.txt")
    annotated = []
    for row in chunks:
        gaz = annotate_gazetteer(row["text"], gazetteer)
        raw = ask(fill(annotate_prompt, text=row["text"]), f"ner:{row['id']}")
        llm_ents = parse_llm_entities(raw, row["text"])
        entities = merge_entities(gaz, llm_ents)
        annotated.append({**row, "entities": entities, "annotate_raw": raw})
        logger.info("annotate %s entities=%d", row["id"], len(entities))
    write_jsonl(run_dir / "annotated.jsonl", annotated)

    logger.info("=== Stage 7: Privacy stats and export ===")
    synth_texts = [row["text"] for row in annotated]
    gold_texts = [row["text"] for row in gold]
    privacy = {
        "lexical_diversity": lexical_diversity(synth_texts),
        "ngram_recall_3": ngram_recall(synth_texts, gold_texts, 3),
        "ngram_recall_5": ngram_recall(synth_texts, gold_texts, 5),
        "entity_counts": entity_counts(annotated),
    }
    write_json(run_dir / "privacy.json", privacy)
    write_jsonl(run_dir / "final.jsonl", annotated)
    write_json(
        run_dir / "run_summary.json",
        {
            "gold": len(gold),
            "seeds": len(seeds),
            "synth_raw": len(raw_rows),
            "filtered": len(filtered),
            "final": len(annotated),
            "privacy": privacy,
            "model": config.model,
        },
    )
    logger.info("final=%d diversity=%.3f", len(annotated), privacy["lexical_diversity"])


if __name__ == "__main__":
    main()
