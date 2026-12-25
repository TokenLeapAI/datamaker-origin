#!/usr/bin/env python3
"""wiki-audit-filter: script filter, exact/MinHash dedup, quality tiers."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import sys

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.dedup import exact_hash, minhash_jaccard, minhash_signature, shingles, tokenize
from lib.io_utils import load_jsonl, write_json, write_jsonl
from lib.scripts import script_filter_text
from lib.tiers import assign_tiers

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


def by_lang(rows: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["lang"], []).append(row)
    return groups


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true", help="No-op; pipeline is LLM-free")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    config = bind_run_output_dir(config, run_dir)
    setup_logging(config)

    logger.info("=== Stage 1: Load ===")
    articles = load_jsonl(config.articles)
    mappings = json.loads(config.wiki_mappings.read_text(encoding="utf-8"))
    write_jsonl(run_dir / "loaded.jsonl", articles)
    logger.info("articles=%d editions=%s", len(articles), sorted({a['lang'] for a in articles}))

    logger.info("=== Stage 2: Script filtering ===")
    script_kept: list[dict] = []
    script_decisions: list[dict] = []
    for row in articles:
        lang = row["lang"]
        info = mappings.get(lang) or {}
        scripts = list(info.get("scripts") or ["Latn"])
        if lang not in mappings:
            logger.warning("unknown lang %s; falling back to Latn", lang)
        original = row.get("text") or ""
        filtered = script_filter_text(original, scripts)
        chars_removed = max(0, len(original) - len(filtered))
        decision = {
            "id": row["id"],
            "lang": lang,
            "scripts": scripts,
            "chars_in": len(original),
            "chars_out": len(filtered),
            "chars_removed": chars_removed,
            "dropped_empty": not filtered.strip(),
        }
        script_decisions.append(decision)
        if filtered.strip():
            kept = dict(row)
            kept["text"] = filtered
            kept["chars_removed_script"] = chars_removed
            script_kept.append(kept)
            logger.info("script keep %s removed_chars=%d", row["id"], chars_removed)
        else:
            logger.info("script drop empty %s", row["id"])
    write_jsonl(run_dir / "script_filtered.jsonl", script_kept)
    write_jsonl(run_dir / "script_decisions.jsonl", script_decisions)
    logger.info("script_kept=%d dropped=%d", len(script_kept), len(articles) - len(script_kept))

    logger.info("=== Stage 3: Exact-match dedup ===")
    exact_kept: list[dict] = []
    exact_dropped: list[dict] = []
    for lang, rows in by_lang(script_kept).items():
        seen: dict[str, str] = {}
        for row in rows:
            digest = exact_hash(row["text"])
            if digest in seen:
                exact_dropped.append(
                    {"id": row["id"], "lang": lang, "hash": digest, "kept_id": seen[digest]}
                )
                logger.info("exact drop %s dup_of=%s", row["id"], seen[digest])
            else:
                seen[digest] = row["id"]
                item = dict(row)
                item["exact_hash"] = digest
                exact_kept.append(item)
    write_jsonl(run_dir / "exact_dedup.jsonl", exact_kept)
    write_jsonl(run_dir / "exact_dropped.jsonl", exact_dropped)
    logger.info("exact_kept=%d dropped=%d", len(exact_kept), len(exact_dropped))

    logger.info("=== Stage 4: MinHash dedup ===")
    minhash_kept: list[dict] = []
    minhash_dropped: list[dict] = []
    for lang, rows in by_lang(exact_kept).items():
        signatures: list[tuple[dict, list[int]]] = []
        for row in rows:
            grams = shingles(tokenize(row["text"]), config.n_shingles)
            sig = minhash_signature(grams, config.minhash_perms)
            duplicate_of = None
            sim = 0.0
            for prev, prev_sig in signatures:
                sim = minhash_jaccard(sig, prev_sig)
                if sim > config.jaccard_threshold:
                    duplicate_of = prev["id"]
                    break
            if duplicate_of:
                minhash_dropped.append(
                    {
                        "id": row["id"],
                        "lang": lang,
                        "duplicate_of": duplicate_of,
                        "jaccard_est": round(sim, 4),
                    }
                )
                logger.info("minhash drop %s near=%s jaccard=%.3f", row["id"], duplicate_of, sim)
            else:
                signatures.append((row, sig))
                minhash_kept.append(row)
    write_jsonl(run_dir / "minhash_dedup.jsonl", minhash_kept)
    write_jsonl(run_dir / "minhash_dropped.jsonl", minhash_dropped)
    logger.info("minhash_kept=%d dropped=%d", len(minhash_kept), len(minhash_dropped))

    logger.info("=== Stage 5: Retention audit + k-means tiers ===")
    raw_groups = by_lang(articles)
    final_groups = by_lang(minhash_kept)
    edition_stats = []
    for lang in sorted(raw_groups):
        raw_docs = raw_groups[lang]
        kept_docs = final_groups.get(lang, [])
        raw_chars = sum(len(r.get("text") or "") for r in raw_docs)
        kept_chars = sum(len(r.get("text") or "") for r in kept_docs)
        stats = {
            "lang": lang,
            "language": (mappings.get(lang) or {}).get("language", lang),
            "raw_docs": len(raw_docs),
            "kept_docs": len(kept_docs),
            "raw_chars": raw_chars,
            "kept_chars": kept_chars,
            "pct_remaining_docs": (100.0 * len(kept_docs) / len(raw_docs)) if raw_docs else 0.0,
            "pct_remaining_chars": (100.0 * kept_chars / raw_chars) if raw_chars else 0.0,
        }
        edition_stats.append(stats)
        logger.info(
            "edition %s remaining_docs=%.1f remaining_chars=%.1f",
            lang,
            stats["pct_remaining_docs"],
            stats["pct_remaining_chars"],
        )
    write_jsonl(run_dir / "edition_stats.jsonl", edition_stats)
    tiers = assign_tiers(edition_stats, config.kmeans_k, config.kmeans_iters, config.seed)
    quality = {
        "k": config.kmeans_k,
        "tiers": [
            {**row, "tier": tiers[row["lang"]]} for row in edition_stats
        ],
    }
    write_json(run_dir / "quality_tiers.json", quality)
    final_rows = []
    for row in minhash_kept:
        item = dict(row)
        item["tier"] = tiers[row["lang"]]
        final_rows.append(item)
    write_jsonl(run_dir / "final.jsonl", final_rows)
    logger.info("tiers=%s final=%d", tiers, len(final_rows))

    summary = {
        "counts": {
            "loaded": len(articles),
            "script_kept": len(script_kept),
            "exact_kept": len(exact_kept),
            "minhash_kept": len(minhash_kept),
            "final": len(final_rows),
            "exact_dropped": len(exact_dropped),
            "minhash_dropped": len(minhash_dropped),
        },
        "hyperparameters": {
            "jaccard_threshold": config.jaccard_threshold,
            "minhash_perms": config.minhash_perms,
            "n_shingles": config.n_shingles,
            "kmeans_k": config.kmeans_k,
        },
        "tiers": tiers,
        "artifacts": [
            "loaded.jsonl",
            "script_filtered.jsonl",
            "script_decisions.jsonl",
            "exact_dedup.jsonl",
            "exact_dropped.jsonl",
            "minhash_dedup.jsonl",
            "minhash_dropped.jsonl",
            "edition_stats.jsonl",
            "quality_tiers.json",
            "final.jsonl",
            "run.log",
        ],
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("wrote %s", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
