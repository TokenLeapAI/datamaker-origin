#!/usr/bin/env python3
"""YuLan-Mini: filter mixed pretraining text and synthesize reasoning records."""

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
from lib.filters import (
    contamination_set,
    has_highlighted_answer,
    heuristic_drop_reason,
    jaccard,
    minhash_key,
    overlap_ratio,
    parse_score,
    shingles,
    topic_recall,
)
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
    random.Random(config.seed)
    client = make_client()
    prompts = {name: load_prompt(_PROJECT, name) for name in (
        "quality.txt",
        "cot.txt",
        "calc_procedure.txt",
        "lean_deduction.txt",
        "lean_abduction.txt",
        "lean_induction.txt",
        "reflection.txt",
    )}

    logger.info("=== Stage 1: Load ===")
    docs = load_jsonl(config.docs)
    eval_rows = load_jsonl(config.eval_docs)
    write_jsonl(run_dir / "loaded_docs.jsonl", docs)
    logger.info("loaded %d docs and %d eval rows", len(docs), len(eval_rows))

    logger.info("=== Stage 2: Near-duplicate removal ===")
    kept, decisions, seen = [], [], []
    for row in docs:
        grams = shingles(row["text"])
        dup_of = None
        for prev in seen:
            if jaccard(grams, prev["grams"]) >= config.near_dup_threshold:
                dup_of = prev["id"]
                break
        rec = {"id": row["id"], "keep": dup_of is None, "dup_of": dup_of, "minhash": minhash_key(row["text"])}
        decisions.append(rec)
        if dup_of is None:
            kept.append(row)
            seen.append({"id": row["id"], "grams": grams})
        else:
            logger.info("drop duplicate %s of %s", row["id"], dup_of)
    write_jsonl(run_dir / "dedup_decisions.jsonl", decisions)
    write_jsonl(run_dir / "deduped.jsonl", kept)
    logger.info("dedup kept %d / %d", len(kept), len(docs))

    logger.info("=== Stage 3: Heuristic filtering ===")
    heur_kept, heur_dec = [], []
    for row in kept:
        min_tok = 3 if row.get("kind") in {"query", "lean"} else config.min_tokens
        reason = heuristic_drop_reason(row, min_tok)
        heur_dec.append({"id": row["id"], "keep": reason is None, "reason": reason})
        if reason is None:
            heur_kept.append(row)
        else:
            logger.info("heuristic drop %s: %s", row["id"], reason)
    write_jsonl(run_dir / "heuristic_decisions.jsonl", heur_dec)
    write_jsonl(run_dir / "heuristic_kept.jsonl", heur_kept)

    logger.info("=== Stage 4: Topic recall ===")
    recalled = []
    for row in heur_kept:
        tags = topic_recall(row)
        item = dict(row)
        item["topics"] = tags
        recalled.append(item)
        logger.info("recall %s -> %s", row["id"], tags)
    write_jsonl(run_dir / "recalled.jsonl", recalled)

    logger.info("=== Stage 5: Quality scoring ===")
    scored, quality_kept = [], []
    for row in recalled:
        if row.get("kind") in {"query", "lean"}:
            item = dict(row)
            item["quality_score"] = 4
            item["quality_raw"] = "seed used for synthesis"
            scored.append(item)
            quality_kept.append(item)
            continue
        raw = chat(
            client,
            fill(prompts["quality.txt"], kind=row.get("kind", ""), text=row["text"]),
            config.model,
            0.0,
            256,
            config.reasoning,
            args.print_llm_io,
            f"quality:{row['id']}",
        )
        score = parse_score(raw) or 3
        item = dict(row)
        item["quality_score"] = score
        item["quality_raw"] = raw
        scored.append(item)
        if score >= config.quality_keep_min:
            quality_kept.append(item)
        else:
            logger.info("quality drop %s score=%s", row["id"], score)
    quality_kept.sort(key=lambda r: r.get("quality_score", 0), reverse=True)
    write_jsonl(run_dir / "quality_scores.jsonl", scored)
    write_jsonl(run_dir / "quality_kept.jsonl", quality_kept)
    logger.info("quality kept %d / %d", len(quality_kept), len(scored))

    logger.info("=== Stage 6: Decontaminate seeds before synthesis ===")
    contam = contamination_set(eval_rows, config.decontam_ngram, config.ngram_max_count)
    seed_kept, seed_decontam = [], []
    for row in quality_kept:
        if row.get("kind") in {"query", "lean"}:
            seed_kept.append(row)
            continue
        ratio = overlap_ratio(row["text"], contam, config.decontam_ngram)
        drop = ratio > config.decontam_overlap
        seed_decontam.append({"id": row["id"], "overlap": round(ratio, 4), "drop": drop, "source": "seed"})
        if drop:
            logger.info("decontam drop seed %s overlap=%.3f", row["id"], ratio)
            continue
        seed_kept.append(row)
    write_jsonl(run_dir / "seed_decontam.jsonl", seed_decontam)

    logger.info("=== Stage 7: Reasoning synthesis ===")
    synthetic = []
    for row in seed_kept:
        kind = row.get("kind")
        if kind in {"math", "code", "science"}:
            raw = chat(
                client,
                fill(prompts["cot.txt"], kind=kind, text=row["text"]),
                config.model,
                config.temperature,
                config.max_tokens,
                config.reasoning,
                args.print_llm_io,
                f"cot:{row['id']}",
            )
            synthetic.append({"id": f"{row['id']}-cot", "source_id": row["id"], "kind": f"{kind}_cot", "text": raw})
        if kind == "query":
            raw = chat(
                client,
                fill(prompts["calc_procedure.txt"], text=row["text"]),
                config.model,
                config.temperature,
                config.max_tokens,
                config.reasoning,
                args.print_llm_io,
                f"calc:{row['id']}",
            )
            synthetic.append({"id": f"{row['id']}-calc", "source_id": row["id"], "kind": "calc_procedure", "text": raw})
        if kind == "math":
            raw = chat(
                client,
                fill(prompts["reflection.txt"], text=row["text"]),
                config.model,
                config.temperature,
                max(config.max_tokens, 1200),
                config.reasoning,
                args.print_llm_io,
                f"reflect:{row['id']}",
            )
            synthetic.append({"id": f"{row['id']}-reflect", "source_id": row["id"], "kind": "reflection", "text": raw})
        if kind == "lean":
            fields = {
                "statement": row.get("statement", row["text"]),
                "state_before": row.get("state_before", ""),
                "state_after": row.get("state_after", ""),
                "tactic": row.get("tactic", ""),
            }
            for primitive, pname in (
                ("deduction", "lean_deduction.txt"),
                ("abduction", "lean_abduction.txt"),
                ("induction", "lean_induction.txt"),
            ):
                raw = chat(
                    client,
                    fill(prompts[pname], **fields),
                    config.model,
                    config.temperature,
                    config.max_tokens,
                    config.reasoning,
                    args.print_llm_io,
                    f"{primitive}:{row['id']}",
                )
                synthetic.append(
                    {
                        "id": f"{row['id']}-{primitive}",
                        "source_id": row["id"],
                        "kind": f"lean_{primitive}",
                        "text": raw,
                    }
                )
    write_jsonl(run_dir / "synthetic_raw.jsonl", synthetic)
    logger.info("synthesized %d records", len(synthetic))

    logger.info("=== Stage 8: Synthetic cleanup ===")
    clean = []
    for row in synthetic:
        reason = None
        if heuristic_drop_reason({"text": row["text"], "kind": "web"}, max(4, config.min_tokens // 2)):
            reason = "garbled_or_short"
        elif row["kind"] in {"math_cot", "calc_procedure", "reflection"} and not has_highlighted_answer(row["text"]):
            reason = "math_missing_highlighted_answer"
        elif row["kind"] == "reflection" and "error" not in row["text"].lower():
            reason = "reflection_missing_error_analysis"
        if reason:
            logger.info("synthetic drop %s: %s", row["id"], reason)
            continue
        clean.append(row)
    write_jsonl(run_dir / "synthetic_clean.jsonl", clean)

    logger.info("=== Stage 9: Decontamination and assemble ===")
    final, decontam = [], list(seed_decontam)
    for row in seed_kept:
        if row.get("kind") in {"query", "lean"}:
            continue
        final.append(
            {
                "id": row["id"],
                "text": row["text"],
                "kind": row.get("kind"),
                "source": "curated",
                "topics": row.get("topics", []),
                "quality_score": row.get("quality_score"),
            }
        )
    for row in clean:
        ratio = overlap_ratio(row["text"], contam, config.decontam_ngram)
        drop = ratio > config.decontam_overlap
        decontam.append({"id": row["id"], "overlap": round(ratio, 4), "drop": drop, "source": "synthetic"})
        if drop:
            logger.info("decontam drop synthetic %s overlap=%.3f", row["id"], ratio)
            continue
        final.append({"id": row["id"], "text": row["text"], "kind": row["kind"], "source": "synthetic"})
    write_jsonl(run_dir / "decontam_decisions.jsonl", decontam)
    write_jsonl(run_dir / "final.jsonl", final)
    write_json(
        run_dir / "run_summary.json",
        {
            "loaded": len(docs),
            "deduped": len(kept),
            "heuristic_kept": len(heur_kept),
            "quality_kept": len(quality_kept),
            "seed_kept": len(seed_kept),
            "synthetic_raw": len(synthetic),
            "synthetic_clean": len(clean),
            "final": len(final),
            "model": config.model,
            "artifacts": [
                "loaded_docs.jsonl",
                "dedup_decisions.jsonl",
                "deduped.jsonl",
                "heuristic_decisions.jsonl",
                "heuristic_kept.jsonl",
                "recalled.jsonl",
                "quality_scores.jsonl",
                "quality_kept.jsonl",
                "seed_decontam.jsonl",
                "synthetic_raw.jsonl",
                "synthetic_clean.jsonl",
                "decontam_decisions.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final), run_dir)


if __name__ == "__main__":
    main()
