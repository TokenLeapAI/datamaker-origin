#!/usr/bin/env python3
"""Typed-position unitization: augment gold spans and infer boundaries."""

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

from lib.augment import MARKER, expand_to_tokens, insert_marker, span_covers_marker
from lib.config import bind_run_output_dir, load_config
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.parse import parse_ner, parse_span
from common_lib.llm import make_client

logger = logging.getLogger(__name__)


def setup_logging(config) -> None:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    logger.handlers.clear()
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    logger.addHandler(console)
    file_handler = logging.FileHandler(config.run_log, "w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    logger.addHandler(file_handler)


def chat(client, *, prompt, name, model, temperature, max_tokens, reasoning, print_llm_io) -> str:
    last = None
    for attempt in range(1, 4):
        if print_llm_io:
            logger.info("=== %s PROMPT BEGIN ===\n%s\n=== %s PROMPT END ===", name.upper(), prompt, name.upper())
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
            logger.info("=== %s RESPONSE BEGIN ===\n%s\n=== %s RESPONSE END ===", name.upper(), raw, name.upper())
        return raw
    raise RuntimeError(f"{name}: {last}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    bind_run_output_dir(config, run_dir)
    setup_logging(config)
    rng = random.Random(config.seed)
    client = make_client()
    llm = dict(
        model=config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        reasoning=config.reasoning,
        print_llm_io=args.print_llm_io,
    )
    now = datetime.now(timezone.utc).isoformat()

    logger.info("=== Stage 1: Load and preprocess ===")
    rows = load_jsonl(config.corpus)
    kept = []
    decisions = []
    negatives = 0
    for row in rows:
        spans = []
        dropped_disc = 0
        for span in row.get("spans") or []:
            if span.get("discontinuous"):
                dropped_disc += 1
                continue
            spans.append(span)
        if row["split"] == "gold" and not spans:
            negatives += 1
            keep = negatives <= config.negative_keep
        else:
            keep = True
        decisions.append({"id": row["id"], "dropped_discontinuous": dropped_disc, "keep": keep})
        if keep:
            kept.append({**row, "spans": spans})
        logger.info("load %s split=%s keep=%s spans=%d", row["id"], row["split"], keep, len(spans))
    write_jsonl(run_dir / "loaded_sentences.jsonl", kept)
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)

    logger.info("=== Stage 2: Typed-position augmentation ===")
    typed = []
    gold_docs = []
    for row in kept:
        if row["split"] != "gold":
            continue
        gold_docs.append(row)
        for i, span in enumerate(row["spans"]):
            index = rng.randrange(span["start"], span["end"])
            marked, marker_index = insert_marker(row["text"], span["start"], span["end"], index)
            typed.append(
                {
                    "id": f"{row['id']}-p{i}",
                    "doc_id": row["id"],
                    "text": row["text"],
                    "marked_text": marked,
                    "marker_index": marker_index,
                    "type": span["type"],
                    "gold_start": span["start"],
                    "gold_end": span["end"],
                    "gold_text": span["text"],
                }
            )
            logger.info("augment %s type=%s marker=%d", row["id"], span["type"], marker_index)
    write_jsonl(run_dir / "typed_positions.jsonl", typed)

    logger.info("=== Stage 3: Mass typed positions ===")
    mass = []
    for row in kept:
        if row["split"] != "mass":
            continue
        for i, pos in enumerate(row.get("positions") or []):
            marked, marker_index = insert_marker(row["text"], pos["index"], pos["index"] + 1, pos["index"])
            mass.append(
                {
                    "id": f"{row['id']}-p{i}",
                    "doc_id": row["id"],
                    "text": row["text"],
                    "marked_text": marked,
                    "marker_index": marker_index,
                    "type": pos["type"],
                }
            )
            logger.info("mass %s type=%s marker=%d char=%s", row["id"], pos["type"], marker_index, row["text"][pos["index"]])
    write_jsonl(run_dir / "mass_positions.jsonl", mass)

    logger.info("=== Stage 4: Span inference ===")
    unitize = load_text_prompt(config.project_root, "unitize")
    exemplar = typed[0]
    prefix = fill(unitize, marked_text=exemplar["marked_text"], entity_type=exemplar["type"]) + exemplar["gold_text"] + "\n"
    inferred = []
    span_filter = []
    by_doc: dict[str, list[dict]] = {}
    for row in mass:
        raw = chat(
            client,
            prompt=prefix + fill(unitize, marked_text=row["marked_text"], entity_type=row["type"]),
            name=f"unitize:{row['id']}",
            **llm,
        )
        span_text = parse_span(raw)
        unmarked = row["marked_text"].replace(MARKER, "", 1)
        bounds = span_covers_marker(unmarked, span_text, row["marker_index"]) if span_text else None
        keep = bounds is not None
        span_filter.append({"id": row["id"], "span_text": span_text, "keep": keep})
        if keep:
            start, end = expand_to_tokens(unmarked, *bounds)
            item = {"start": start, "end": end, "type": row["type"], "text": unmarked[start:end]}
            by_doc.setdefault(row["doc_id"], []).append(item)
            inferred.append({"id": row["id"], "doc_id": row["doc_id"], **item})
        logger.info("infer %s span=%s keep=%s", row["id"], span_text, keep)
    write_jsonl(run_dir / "inferred_spans.jsonl", inferred)
    write_jsonl(run_dir / "span_filter.jsonl", span_filter)

    logger.info("=== Stage 5: Merge gold and gold-like annotations ===")
    merged = []
    for row in gold_docs:
        merged.append({"id": row["id"], "text": row["text"], "spans": row["spans"], "source": "gold", "model": config.model, "generated_at": now})
    text_by_id = {row["id"]: row["text"] for row in kept}
    for doc_id, spans in by_doc.items():
        merged.append({"id": doc_id, "text": text_by_id[doc_id], "spans": spans, "source": "gold_like", "model": config.model, "generated_at": now})
    write_jsonl(run_dir / "merged.jsonl", merged)

    logger.info("=== Stage 6: Silver remainder annotation ===")
    ner = load_text_prompt(config.project_root, "ner")
    example = gold_docs[0]
    example_out = "[" + ", ".join(f'("{sp["text"]}", "{sp["type"]}")' for sp in example["spans"]) + "]"
    silver_prefix = fill(ner, text=example["text"]) + example_out + "\n"
    silver = []
    for row in kept:
        if row["split"] != "unlabeled":
            continue
        raw = chat(client, prompt=silver_prefix + fill(ner, text=row["text"]), name=f"ner:{row['id']}", **llm)
        allowed = {"protein", "DNA", "RNA", "cell line", "cell type"}
        spans = []
        for span_text, span_type in parse_ner(raw):
            if span_type not in allowed:
                logger.info("drop silver type %s %s", row["id"], span_type)
                continue
            start = row["text"].find(span_text)
            if start >= 0:
                spans.append({"start": start, "end": start + len(span_text), "type": span_type, "text": span_text})
        silver.append({"id": row["id"], "text": row["text"], "spans": spans, "source": "silver", "model": config.model, "generated_at": now})
        logger.info("silver %s spans=%d", row["id"], len(spans))
    write_jsonl(run_dir / "silver.jsonl", silver)
    final_rows = merged + silver
    write_jsonl(run_dir / "final.jsonl", final_rows)
    write_json(
        run_dir / "run_summary.json",
        {
            "loaded": len(kept),
            "typed_positions": len(typed),
            "inferred": len(inferred),
            "merged": len(merged),
            "silver": len(silver),
            "final": len(final_rows),
            "model": config.model,
        },
    )
    logger.info("done final=%d run_dir=%s", len(final_rows), run_dir)
    return 0 if inferred and final_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
