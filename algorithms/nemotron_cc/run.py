#!/usr/bin/env python3
"""Nemotron-CC: extract, filter, bucket, and synthesize Common Crawl-style text."""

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
from lib.extract import detect_english, extract_text
from lib.filters import (
    chunk_segments,
    exact_key,
    heuristic_drop_reason,
    jaccard,
    map_score_to_bucket,
    table2_label,
    tokenize,
)
from lib.io_utils import fill, load_jsonl, load_prompt, write_json, write_jsonl
from lib.parse import clean_synthetic, is_incomplete, parse_qa_pairs, parse_quality
from common_lib.llm import make_client

logger = logging.getLogger(__name__)
QUALITY_PROMPTS = (
    ("edu", "quality_edu.txt"),
    ("instruct", "quality_instruct.txt"),
    ("dclm", "quality_dclm.txt"),
)
HQ_PROMPTS = (
    ("wikipedia", "wikipedia.txt"),
    ("diverse_qa", "diverse_qa.txt"),
    ("distill", "distill.txt"),
    ("extract_knowledge", "extract_knowledge.txt"),
    ("knowledge_list", "knowledge_list.txt"),
)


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


def assign_quality_labels(rows: list[dict]) -> None:
    # Paper rank buckets need a large corpus; tiny-run maps the 0-5 ensemble score onto 0-19.
    for row in rows:
        bucket = map_score_to_bucket(row["ensemble_score"])
        row["bucket"] = bucket
        row["quality_label"] = table2_label(bucket)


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

    logger.info("=== Stage 1: Load and extract ===")
    docs = load_jsonl(config.docs)
    write_jsonl(run_dir / "loaded_docs.jsonl", docs)
    extracted = []
    for doc in docs:
        text, extractor = extract_text(doc)
        row = {
            "doc_id": doc.get("doc_id"),
            "url": doc.get("url"),
            "text": text,
            "extractor": extractor,
            "n_chars": len(text),
        }
        extracted.append(row)
        logger.info("extract %s via %s chars=%d", row["doc_id"], extractor, row["n_chars"])
    write_jsonl(run_dir / "extracted.jsonl", extracted)
    logger.info("loaded=%d extracted=%d", len(docs), len(extracted))

    logger.info("=== Stage 2: Language identification ===")
    lang_decisions = []
    english = []
    for doc in extracted:
        keep, lang, score = detect_english(doc["text"])
        if not doc["text"].strip():
            keep = False
            lang = "empty"
        lang_decisions.append(
            {"doc_id": doc["doc_id"], "keep": keep, "lang": lang, "score": score}
        )
        logger.info("lang %s keep=%s lang=%s score=%.2f", doc["doc_id"], keep, lang, score)
        if keep:
            english.append(doc)
    write_jsonl(run_dir / "lang_decisions.jsonl", lang_decisions)
    write_jsonl(run_dir / "english_docs.jsonl", english)
    logger.info("english=%d dropped=%d", len(english), len(extracted) - len(english))

    logger.info("=== Stage 3: Deduplicate ===")
    seen_exact: dict[str, str] = {}
    kept_texts: list[tuple[str, str]] = []
    dedup_decisions = []
    deduped = []
    for doc in english:
        key = exact_key(doc["text"])
        reason = None
        if key in seen_exact:
            reason = f"exact_dup:{seen_exact[key]}"
        else:
            for prev_id, prev_text in kept_texts:
                sim = jaccard(doc["text"], prev_text)
                if sim >= config.near_dup_threshold:
                    reason = f"near_dup:{prev_id}:{sim:.2f}"
                    break
        keep = reason is None
        dedup_decisions.append({"doc_id": doc["doc_id"], "keep": keep, "reason": reason or "keep"})
        logger.info("dedup %s keep=%s reason=%s", doc["doc_id"], keep, reason or "keep")
        if keep:
            seen_exact[key] = doc["doc_id"]
            kept_texts.append((doc["doc_id"], doc["text"]))
            deduped.append(doc)
    write_jsonl(run_dir / "dedup_decisions.jsonl", dedup_decisions)
    write_jsonl(run_dir / "deduped.jsonl", deduped)
    logger.info("deduped=%d dropped=%d", len(deduped), len(english) - len(deduped))

    logger.info("=== Stage 4: Ensemble quality labeling ===")
    quality_rows = []
    for doc in deduped:
        scores = {}
        for name, prompt_name in QUALITY_PROMPTS:
            prompt = fill(load_prompt(config.project_root, prompt_name), text=doc["text"])
            raw = chat(
                client,
                prompt,
                config.model,
                0.0,
                128,
                config.reasoning,
                args.print_llm_io,
                f"quality:{name}:{doc['doc_id']}",
            )
            parsed = parse_quality(raw)
            scores[name] = 0 if parsed is None else parsed["score"]
        ensemble = max(scores.values()) if scores else 0
        row = {
            "doc_id": doc["doc_id"],
            "url": doc.get("url"),
            "text": doc["text"],
            "scores": scores,
            "ensemble_score": ensemble,
        }
        quality_rows.append(row)
        logger.info("quality %s scores=%s ensemble=%d", doc["doc_id"], scores, ensemble)
    assign_quality_labels(quality_rows)
    write_jsonl(run_dir / "quality_scores.jsonl", quality_rows)
    write_jsonl(run_dir / "bucketed.jsonl", quality_rows)
    for row in quality_rows:
        logger.info("bucket %s bucket=%d label=%s", row["doc_id"], row["bucket"], row["quality_label"])

    logger.info("=== Stage 5: Selective heuristic filtering ===")
    heuristic_decisions = []
    filtered = []
    for row in quality_rows:
        apply = row["quality_label"] in {"Low", "Medium-Low"}
        reason = heuristic_drop_reason(row["text"]) if apply else None
        keep = reason is None
        heuristic_decisions.append(
            {
                "doc_id": row["doc_id"],
                "quality_label": row["quality_label"],
                "applied": apply,
                "keep": keep,
                "reason": reason or ("skip_high_quality" if not apply else "keep"),
            }
        )
        logger.info(
            "heuristic %s label=%s applied=%s keep=%s reason=%s",
            row["doc_id"],
            row["quality_label"],
            apply,
            keep,
            heuristic_decisions[-1]["reason"],
        )
        if keep:
            filtered.append(row)
    write_jsonl(run_dir / "heuristic_decisions.jsonl", heuristic_decisions)
    write_jsonl(run_dir / "filtered.jsonl", filtered)
    logger.info("filtered=%d dropped=%d", len(filtered), len(quality_rows) - len(filtered))

    logger.info("=== Stage 6: Synthetic generation ===")
    synthetic_raw = []
    for row in filtered:
        jobs = []
        if row["quality_label"] == "Low":
            jobs = [("wikipedia", "wikipedia.txt")]
        elif row["quality_label"] == "High":
            jobs = list(HQ_PROMPTS)
        for prompt_name, filename in jobs:
            segments = chunk_segments(row["text"], config.chunk_tokens)
            logger.info("chunk %s %s segments=%d", row["doc_id"], prompt_name, len(segments))
            for seg_idx, segment in enumerate(segments):
                prompt = fill(load_prompt(config.project_root, filename), **{"DOCUMENT SEGMENT": segment})
                raw = chat(
                    client,
                    prompt,
                    config.model,
                    config.temperature,
                    config.max_tokens,
                    config.reasoning,
                    args.print_llm_io,
                    f"synth:{prompt_name}:{row['doc_id']}:{seg_idx}",
                )
                item = {
                    "doc_id": row["doc_id"],
                    "quality_label": row["quality_label"],
                    "prompt": prompt_name,
                    "segment_id": seg_idx,
                    "source_text": segment,
                    "raw": raw,
                }
                synthetic_raw.append(item)
                preview = raw.replace("\n", " ")[:80]
                logger.info("synth %s %s seg=%d preview=%s", row["doc_id"], prompt_name, seg_idx, preview)
    write_jsonl(run_dir / "synthetic_raw.jsonl", synthetic_raw)
    logger.info("synthetic_raw=%d", len(synthetic_raw))

    logger.info("=== Stage 7: Postprocess synthetic and write final ===")
    cleaned_segments = []
    for item in synthetic_raw:
        cleaned = clean_synthetic(item["raw"])
        text = cleaned
        if item["prompt"] == "diverse_qa":
            pairs = parse_qa_pairs(cleaned)
            rng.shuffle(pairs)
            keep_n = min(config.max_qa_pairs, max(1, len(tokenize(item["source_text"])) // 12), len(pairs) or 1)
            pairs = pairs[:keep_n]
            qa_text = "\n".join(f"Question: {p['question']} Answer: {p['answer']}" for p in pairs)
            text = item["source_text"].rstrip() + ("\n" + qa_text if qa_text else "")
        reason = None
        if is_incomplete(cleaned if item["prompt"] != "diverse_qa" else text):
            reason = "incomplete"
        elif len(tokenize(text)) < config.min_synth_tokens:
            reason = "under_length"
        keep = reason is None
        row = {**item, "text": text, "keep": keep, "reason": reason or "keep"}
        cleaned_segments.append(row)
        logger.info(
            "clean %s %s seg=%s keep=%s reason=%s tokens=%d",
            item["doc_id"],
            item["prompt"],
            item.get("segment_id"),
            keep,
            row["reason"],
            len(tokenize(text)),
        )

    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in cleaned_segments:
        grouped.setdefault((row["doc_id"], row["prompt"]), []).append(row)
    synthetic_clean = []
    for (doc_id, prompt_name), parts in grouped.items():
        kept_parts = [part for part in parts if part["keep"]]
        if prompt_name == "wikipedia" and kept_parts:
            text = "\n".join(part["text"] for part in kept_parts)
            merged = {
                **kept_parts[0],
                "text": text,
                "keep": True,
                "reason": "keep",
                "n_segments": len(parts),
            }
            synthetic_clean.append(merged)
            logger.info("concat wikipedia %s segments=%d tokens=%d", doc_id, len(kept_parts), len(tokenize(text)))
        else:
            synthetic_clean.extend(parts)
    write_jsonl(run_dir / "synthetic_clean.jsonl", synthetic_clean)

    final = []
    for row in filtered:
        final.append(
            {
                "record_id": f"real:{row['doc_id']}",
                "doc_id": row["doc_id"],
                "kind": "real",
                "quality_label": row["quality_label"],
                "prompt": None,
                "text": row["text"],
                "hq_subset": row["quality_label"] in {"High", "Medium-High"},
            }
        )
    for row in synthetic_clean:
        if not row["keep"]:
            continue
        final.append(
            {
                "record_id": f"synth:{row['doc_id']}:{row['prompt']}",
                "doc_id": row["doc_id"],
                "kind": "synthetic",
                "quality_label": row["quality_label"],
                "prompt": row["prompt"],
                "text": row["text"],
                "hq_subset": row["quality_label"] == "High",
                "model": config.model,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            }
        )
    write_jsonl(run_dir / "final.jsonl", final)
    write_json(
        run_dir / "run_summary.json",
        {
            "loaded": len(docs),
            "extracted": len(extracted),
            "english": len(english),
            "deduped": len(deduped),
            "filtered": len(filtered),
            "synthetic_raw": len(synthetic_raw),
            "synthetic_kept": sum(1 for row in synthetic_clean if row["keep"]),
            "final": len(final),
            "artifacts": [
                "loaded_docs.jsonl",
                "extracted.jsonl",
                "lang_decisions.jsonl",
                "english_docs.jsonl",
                "dedup_decisions.jsonl",
                "deduped.jsonl",
                "quality_scores.jsonl",
                "bucketed.jsonl",
                "heuristic_decisions.jsonl",
                "filtered.jsonl",
                "synthetic_raw.jsonl",
                "synthetic_clean.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final), run_dir)


if __name__ == "__main__":
    main()
