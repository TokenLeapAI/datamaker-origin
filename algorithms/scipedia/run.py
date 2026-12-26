#!/usr/bin/env python3
"""SciPedia: scientific-document cleaning and pedagogical augmentation."""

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
from lib.curate import (
    chunk_text,
    contaminated,
    english_ratio,
    garbled_ratio,
    is_educational,
    keyword_discipline,
    minhash_lsh_drop,
    ngrams,
    url_dedup,
)
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.parse import extract_json_object, parse_cleaned, parse_fidelity, parse_kind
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
    config = bind_run_output_dir(config, run_dir)
    setup_logging(config)
    client = make_client()
    now = datetime.now(timezone.utc).isoformat()

    clean_tmpl = load_text_prompt(config.project_root, "clean")
    augment_tmpl = load_text_prompt(config.project_root, "augment")
    kind_tmpl = load_text_prompt(config.project_root, "kind")
    disc_tmpl = load_text_prompt(config.project_root, "discipline")
    fid_tmpl = load_text_prompt(config.project_root, "fidelity")

    logger.info("=== Stage 1: Load documents ===")
    docs = load_jsonl(config.documents)
    benches = load_jsonl(config.benchmarks)
    write_jsonl(run_dir / "loaded.jsonl", docs)
    logger.info("docs=%d benches=%d", len(docs), len(benches))

    logger.info("=== Stage 2: URL + MinHash dedup ===")
    url_kept, url_dropped = url_dedup(docs)
    kept, mh_dropped = minhash_lsh_drop(url_kept, config.minhash_bands, config.minhash_rows)
    dropped = url_dropped + mh_dropped
    write_jsonl(run_dir / "dedup_kept.jsonl", kept)
    write_jsonl(run_dir / "dedup_dropped.jsonl", dropped)
    logger.info("dedup kept=%d dropped=%d", len(kept), len(dropped))

    logger.info("=== Stage 3: Basic filters ===")
    decisions, filtered = [], []
    for doc in kept:
        text = doc.get("text") or ""
        reasons = []
        nbytes = len(text.encode("utf-8"))
        if nbytes < config.min_bytes:
            reasons.append("size")
        if not is_educational(doc):
            reasons.append("category")
        if garbled_ratio(text) > config.garbled_threshold:
            reasons.append("garbled")
        if english_ratio(text) < 0.8:
            reasons.append("language")
        rec = {"id": doc["id"], "keep": not reasons, "reasons": reasons, "bytes": nbytes}
        decisions.append(rec)
        if reasons:
            logger.info("filter drop %s %s", doc["id"], reasons)
        else:
            filtered.append(doc)
            logger.info("filter keep %s", doc["id"])
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)
    write_jsonl(run_dir / "filtered.jsonl", filtered)

    logger.info("=== Stage 4: Classify discipline and book/paper ===")
    classified = []
    for doc in filtered:
        item = dict(doc)
        if not item.get("discipline"):
            raw = chat(
                client,
                prompt=fill(disc_tmpl, text=item["text"][:1500]),
                name=f"disc_{item['id']}",
                model=config.model,
                temperature=config.judge_temperature,
                max_tokens=256,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            obj = extract_json_object(raw) or {}
            item["discipline"] = obj.get("discipline") or keyword_discipline(item["text"])
            item["discipline_source"] = "llm"
        else:
            item["discipline_source"] = "metadata"
        if item.get("kind") in {"book", "paper"}:
            item["kind_source"] = "metadata"
        else:
            raw = chat(
                client,
                prompt=fill(kind_tmpl, text_sample=item["text"][:1500]),
                name=f"kind_{item['id']}",
                model=config.model,
                temperature=config.judge_temperature,
                max_tokens=256,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            item["kind"] = parse_kind(raw) or "paper"
            item["kind_source"] = "llm"
        classified.append(item)
        logger.info("classify %s kind=%s disc=%s", item["id"], item["kind"], item["discipline"])
    write_jsonl(run_dir / "classified.jsonl", classified)

    logger.info("=== Stage 5: Content cleaning ===")
    cleaned_chunks, cleaned_docs = [], []
    for doc in classified:
        parts = []
        for i, chunk in enumerate(chunk_text(doc["text"], config.clean_chunk_chars)):
            raw = chat(
                client,
                prompt=fill(clean_tmpl, chunk=chunk),
                name=f"clean_{doc['id']}_{i}",
                model=config.model,
                temperature=config.clean_temperature,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            cleaned = parse_cleaned(raw)
            cleaned_chunks.append({"id": doc["id"], "chunk": i, "raw": raw, "cleaned": cleaned})
            if cleaned:
                parts.append(cleaned)
            logger.info("clean %s chunk %d kept_chars=%d", doc["id"], i, len(cleaned or ""))
        text = "\n".join(parts).strip()
        if text:
            cleaned_docs.append({**doc, "cleaned_text": text})
        else:
            logger.info("clean drop empty %s", doc["id"])
    write_jsonl(run_dir / "cleaned_chunks.jsonl", cleaned_chunks)
    write_jsonl(run_dir / "cleaned.jsonl", cleaned_docs)

    logger.info("=== Stage 6: Pedagogical augmentation ===")
    augmented = []
    for doc in cleaned_docs:
        if doc.get("kind") != "paper":
            augmented.append({**doc, "text": doc["cleaned_text"], "stage": "cleaned"})
            logger.info("book passthrough %s", doc["id"])
            continue
        parts = []
        for i, chunk in enumerate(chunk_text(doc["cleaned_text"], config.augment_chunk_chars)):
            raw = chat(
                client,
                prompt=fill(augment_tmpl, chunk=chunk),
                name=f"aug_{doc['id']}_{i}",
                model=config.model,
                temperature=config.augment_temperature,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            rewrite = (raw or "").strip()
            parts.append(rewrite or chunk)
            logger.info("augment %s chunk %d chars=%d", doc["id"], i, len(rewrite))
        augmented.append({**doc, "text": "\n".join(parts).strip(), "stage": "augmented"})
    write_jsonl(run_dir / "augmented.jsonl", augmented)

    logger.info("=== Stage 7: Fidelity check ===")
    fidelity_rows, faithful = [], []
    for doc in augmented:
        if doc.get("stage") != "augmented":
            faithful.append(doc)
            continue
        raw = chat(
            client,
            prompt=fill(fid_tmpl, original=doc["cleaned_text"], rewrite=doc["text"]),
            name=f"fid_{doc['id']}",
            model=config.model,
            temperature=config.judge_temperature,
            max_tokens=512,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        score = parse_fidelity(raw)
        rec = {"id": doc["id"], "score": score, "raw": raw, "keep": score is None or score >= config.fidelity_threshold}
        fidelity_rows.append(rec)
        if rec["keep"]:
            faithful.append(doc)
            logger.info("fidelity keep %s score=%s", doc["id"], score)
        else:
            logger.info("fidelity drop %s score=%s", doc["id"], score)
    write_jsonl(run_dir / "fidelity.jsonl", fidelity_rows)

    logger.info("=== Stage 8: 20-gram decontamination ===")
    bench_ngrams: set[str] = set()
    for row in benches:
        bench_ngrams |= ngrams(row.get("text") or "", config.decontam_ngram)
    final, decontam_dropped = [], []
    for doc in faithful:
        source = (doc.get("cleaned_text") or "") + "\n" + (doc.get("text") or "")
        if contaminated(source, bench_ngrams, config.decontam_ngram):
            decontam_dropped.append({"id": doc["id"], "reason": "20gram"})
            logger.info("decontam drop %s", doc["id"])
            continue
        final.append(
            {
                "id": doc["id"],
                "url": doc.get("url", ""),
                "kind": doc.get("kind", ""),
                "discipline": doc.get("discipline", ""),
                "text": doc["text"],
                "stage": doc.get("stage", ""),
                "model": config.model,
                "generated_at": now,
            }
        )
        logger.info("final keep %s chars=%d", doc["id"], len(doc["text"]))
    write_jsonl(run_dir / "decontam_dropped.jsonl", decontam_dropped)
    write_jsonl(run_dir / "final.jsonl", final)
    summary = {
        "n_loaded": len(docs),
        "n_dedup": len(kept),
        "n_filtered": len(filtered),
        "n_cleaned": len(cleaned_docs),
        "n_final": len(final),
        "model": config.model,
        "artifacts": [
            "loaded.jsonl",
            "dedup_kept.jsonl",
            "dedup_dropped.jsonl",
            "filter_decisions.jsonl",
            "filtered.jsonl",
            "classified.jsonl",
            "cleaned_chunks.jsonl",
            "cleaned.jsonl",
            "augmented.jsonl",
            "fidelity.jsonl",
            "decontam_dropped.jsonl",
            "final.jsonl",
        ],
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("=== Done: final=%d run_dir=%s ===", len(final), run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
