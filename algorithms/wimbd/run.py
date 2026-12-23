#!/usr/bin/env python3
"""WIMBD-style corpus audit (quick run; LLM-free)."""
from __future__ import annotations
import argparse, hashlib, logging, re, sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT))
from lib.config import bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, load_jsonl, write_json, write_jsonl

logger = logging.getLogger(__name__)
EMAIL = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
PHONE = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b")
IP = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b")
_TOKEN = re.compile(r"[a-z0-9]+|\?+")


def setup_logging(config):
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger(); root.handlers.clear(); root.setLevel(logging.DEBUG)
    c = logging.StreamHandler(); c.setLevel(logging.INFO)
    c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")); root.addHandler(c)
    f = logging.FileHandler(config.run_log, "w", encoding="utf-8"); f.setLevel(logging.DEBUG)
    f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")); root.addHandler(f)


def ngrams(text: str, n: int):
    toks = _TOKEN.findall((text or "").lower())
    if len(toks) < n:
        return []
    return [" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--print-llm-io", action="store_true", help="No-op")
    args = ap.parse_args()
    config = load_config(Path(args.config))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    config = bind_run_output_dir(config, run_dir)
    setup_logging(config)

    logger.info("=== Stage 1: Load ===")
    docs = load_jsonl(config.documents)
    benches = load_jsonl(config.benchmarks)
    write_jsonl(run_dir / "loaded.jsonl", docs)
    logger.info("docs=%d benchmarks=%d", len(docs), len(benches))

    logger.info("=== Stage 2: Exact duplicates (MD5) ===")
    by_hash: dict[str, list[str]] = {}
    for d in docs:
        h = hashlib.md5((d.get("text") or "").encode("utf-8")).hexdigest()
        by_hash.setdefault(h, []).append(d["id"])
        append_jsonl(run_dir / "dup_report.jsonl", {"id": d["id"], "md5": h})
    n_dup_groups = sum(1 for ids in by_hash.values() if len(ids) > 1)
    logger.info("dup_groups=%d", n_dup_groups)

    logger.info("=== Stage 3: N-gram counts ===")
    counts: Counter[str] = Counter()
    for d in docs:
        counts.update(ngrams(d.get("text", ""), config.ngram_n))
    top = counts.most_common(20)
    write_json(run_dir / "ngrams.json", {"n": config.ngram_n, "top": top, "unique": len(counts)})
    logger.info("unique_ngrams=%d top=%s", len(counts), top[:3])

    logger.info("=== Stage 4: PII regex ===")
    pii_n = 0
    for d in docs:
        text = d.get("text") or ""
        hits = {
            "email": EMAIL.findall(text),
            "phone": PHONE.findall(text),
            "ip": IP.findall(text),
        }
        n = sum(len(v) for v in hits.values())
        if n:
            pii_n += 1
        append_jsonl(run_dir / "pii_hits.jsonl", {"id": d["id"], "hits": hits, "n_hits": n})
        logger.info("%s pii_hits=%d", d["id"], n)

    logger.info("=== Stage 5: Contamination (upper bound) ===")
    contaminated = 0
    for b in benches:
        fields = [str(x) for x in b.get("inputs", [])]
        hit_docs = []
        for d in docs:
            text = d.get("text") or ""
            if fields and all(f in text for f in fields):
                hit_docs.append(d["id"])
        row = {"benchmark_id": b["id"], "contaminated": bool(hit_docs), "docs": hit_docs}
        if hit_docs:
            contaminated += 1
        append_jsonl(run_dir / "contamination.jsonl", row)
        logger.info("%s contaminated=%s", b["id"], bool(hit_docs))

    write_json(
        run_dir / "run_summary.json",
        {
            "docs": len(docs),
            "dup_groups": n_dup_groups,
            "docs_with_pii": pii_n,
            "contaminated_benchmarks": contaminated,
            "artifacts": [
                "loaded.jsonl",
                "dup_report.jsonl",
                "ngrams.json",
                "pii_hits.jsonl",
                "contamination.jsonl",
                "run.log",
            ],
        },
    )
    logger.info("done run_dir=%s", run_dir)


if __name__ == "__main__":
    main()
