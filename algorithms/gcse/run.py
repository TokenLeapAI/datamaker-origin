#!/usr/bin/env python3
"""GCSE: extract knowledge, synthesize contrastive sentences, and filter triplets."""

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
from lib.io_utils import fill, load_jsonl, load_prompt, write_json, write_jsonl
from lib.kg import (
    build_kg,
    extract_entities,
    jaccard,
    parse_generated_text,
    parse_json_obj,
    replacement_for,
)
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
    config.run_log.write_text("", encoding="utf-8")
    file_handler = logging.FileHandler(config.run_log, "a", encoding="utf-8")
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
                timeout=90,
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
    stamp = datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S")
    run_dir = config.output_dir / stamp
    bind_run_output_dir(config, run_dir)
    setup_logging(config)
    rng = random.Random(config.seed)
    client = make_client()
    prompts = {name: load_prompt(_PROJECT, name) for name in (
        "extract.txt",
        "rewrite.txt",
        "antisense.txt",
        "entity_revision.txt",
        "quantity_revision.txt",
    )}

    logger.info("=== Stage 1: Load ===")
    sents = load_jsonl(config.sents)
    write_jsonl(run_dir / "loaded_sents.jsonl", sents)
    logger.info("loaded %d sentences", len(sents))

    logger.info("=== Stage 2: Knowledge extraction ===")
    extracted = []
    for row in sents:
        raw = chat(
            client,
            fill(prompts["extract.txt"], input_text=row["text"]),
            config.model,
            0.0,
            config.max_tokens,
            config.reasoning,
            args.print_llm_io,
            f"extract:{row['id']}",
        )
        parsed = parse_json_obj(raw)
        ents = extract_entities(parsed, row["text"])
        item = dict(row)
        item["extraction_raw"] = raw
        item["parsed"] = parsed
        item["entities"] = ents
        extracted.append(item)
        logger.info("extract %s entities=%s", row["id"], [e["text"] for e in ents])
    write_jsonl(run_dir / "extracted.jsonl", extracted)

    logger.info("=== Stage 3: Entity KG ===")
    kg = build_kg(extracted)
    write_json(run_dir / "entity_kg.json", kg)
    logger.info("kg nodes=%d hard=%d soft=%d", len(kg["nodes"]), len(kg["hard_edges"]), len(kg["soft_edges"]))

    logger.info("=== Stage 4: Synthesis ===")
    raw_rows = []
    for row in extracted:
        rewrite = chat(
            client,
            fill(prompts["rewrite.txt"], input_text=row["text"]),
            config.model,
            config.temperature,
            config.max_tokens,
            config.reasoning,
            args.print_llm_io,
            f"rewrite:{row['id']}",
        )
        antisense = chat(
            client,
            fill(prompts["antisense.txt"], input_text=row["text"]),
            config.model,
            config.temperature,
            config.max_tokens,
            config.reasoning,
            args.print_llm_io,
            f"antisense:{row['id']}",
        )
        entity_neg = ""
        qty_neg = ""
        ents = row.get("entities") or []
        if ents:
            target = ents[0]
            repl = replacement_for(target, kg, ents)
            if repl:
                entity_neg = chat(
                    client,
                    fill(
                        prompts["entity_revision.txt"],
                        ori_entities=target["text"],
                        replace_entities=repl,
                        input_text=row["text"],
                    ),
                    config.model,
                    config.temperature,
                    config.max_tokens,
                    config.reasoning,
                    args.print_llm_io,
                    f"entity:{row['id']}",
                )
            qty = target.get("quantity")
            if qty not in (None, ""):
                try:
                    new_number = int(qty) + 1
                except (TypeError, ValueError):
                    new_number = 2
                qty_neg = chat(
                    client,
                    fill(
                        prompts["quantity_revision.txt"],
                        subject_text=target["text"],
                        new_number=new_number,
                        input_text=row["text"],
                    ),
                    config.model,
                    config.temperature,
                    config.max_tokens,
                    config.reasoning,
                    args.print_llm_io,
                    f"qty:{row['id']}",
                )
        raw_rows.append(
            {
                "id": row["id"],
                "ori": row["text"],
                "rewrite_raw": rewrite,
                "antisense_raw": antisense,
                "entity_raw": entity_neg,
                "quantity_raw": qty_neg,
            }
        )
    write_jsonl(run_dir / "synthetic_raw.jsonl", raw_rows)

    logger.info("=== Stage 5: Parse ===")
    parsed_rows = []
    for row in raw_rows:
        item = {
            "id": row["id"],
            "ori": row["ori"],
            "pos": parse_generated_text(row["rewrite_raw"]) or row["ori"],
            "neg_antisense": parse_generated_text(row["antisense_raw"]),
            "neg_entity": parse_generated_text(row["entity_raw"]) if row["entity_raw"] else "",
            "neg_quantity": parse_generated_text(row["quantity_raw"]) if row["quantity_raw"] else "",
        }
        parsed_rows.append(item)
        logger.info("parsed %s pos=%s", row["id"], item["pos"][:80])
    write_jsonl(run_dir / "synthetic_parsed.jsonl", parsed_rows)

    logger.info("=== Stage 6: Filter triplets ===")
    others = [r["text"] for r in sents]
    final, decisions = [], []
    for row in parsed_rows:
        pos_sim = jaccard(row["ori"], row["pos"])
        pos, pos_source = row["pos"], "rewrite"
        if pos_sim < config.alpha:
            pos, pos_source = row["ori"], "fallback_ori"
            logger.info("positive fallback %s sim=%.3f", row["id"], pos_sim)
        candidates = [
            ("antisense", row["neg_antisense"]),
            ("entity", row["neg_entity"]),
            ("quantity", row["neg_quantity"]),
        ]
        chosen_neg, neg_source, neg_sim = None, None, None
        for name, text in candidates:
            if not text:
                continue
            sim = jaccard(row["ori"], text)
            if sim <= config.beta:
                chosen_neg, neg_source, neg_sim = text, name, sim
                break
        if chosen_neg is None:
            pool = [t for t in others if t != row["ori"]]
            chosen_neg = rng.choice(pool) if pool else row["ori"]
            neg_source, neg_sim = "inbatch", jaccard(row["ori"], chosen_neg)
            logger.info("negative fallback %s", row["id"])
        rec = {
            "id": row["id"],
            "ori": row["ori"],
            "pos": pos,
            "neg": chosen_neg,
            "pos_sim": round(pos_sim, 4),
            "neg_sim": round(neg_sim or 0.0, 4),
            "pos_source": pos_source,
            "neg_source": neg_source,
        }
        decisions.append(rec)
        final.append(rec)
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)
    write_jsonl(run_dir / "final.jsonl", final)
    write_json(
        run_dir / "run_summary.json",
        {
            "loaded": len(sents),
            "extracted": len(extracted),
            "kg_nodes": len(kg["nodes"]),
            "synthetic": len(raw_rows),
            "final": len(final),
            "alpha": config.alpha,
            "beta": config.beta,
            "model": config.model,
            "artifacts": [
                "loaded_sents.jsonl",
                "extracted.jsonl",
                "entity_kg.json",
                "synthetic_raw.jsonl",
                "synthetic_parsed.jsonl",
                "filter_decisions.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final), run_dir)


if __name__ == "__main__":
    main()
