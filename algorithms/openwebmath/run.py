#!/usr/bin/env python3
"""OpenWebMath-style math web text curation (quick run; LLM-free)."""
from __future__ import annotations
import argparse, logging, math, re, sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT))
from lib.config import bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, load_jsonl, write_json, write_jsonl

logger = logging.getLogger(__name__)
MATH_MARKERS = ("mathjax", "<math", "\\frac", "\\sum", "\\int", "$$", "$")
BLACKLIST_DOMAINS = {"profiles.example.com", "search.example.com"}
_TOKEN = re.compile(r"[a-z0-9\\\\]+")
PROOF_SEED = "theorem proof lemma equation integral derivative algebra calculus matrix"


def setup_logging(config):
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger(); root.handlers.clear(); root.setLevel(logging.DEBUG)
    c = logging.StreamHandler(); c.setLevel(logging.INFO)
    c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")); root.addHandler(c)
    f = logging.FileHandler(config.run_log, "w", encoding="utf-8"); f.setLevel(logging.DEBUG)
    f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")); root.addHandler(f)


def has_latex(text: str) -> bool:
    t = (text or "").lower()
    return any(m in t for m in MATH_MARKERS)


def math_score(text: str) -> float:
    toks = _TOKEN.findall((text or "").lower())
    if not toks:
        return 0.0
    mathish = sum(1 for w in toks if w in {"theorem", "proof", "lemma", "equation", "integral", "derivative", "algebra", "matrix", "frac", "sum"} or w.startswith("\\"))
    return mathish / len(toks)


def unigram_ppl(text: str, ref: Counter) -> float:
    toks = _TOKEN.findall((text or "").lower())
    if not toks:
        return 1e9
    total = sum(ref.values()) + len(ref)
    ll = 0.0
    for w in toks:
        p = (ref[w] + 1) / total
        ll += math.log(p)
    return math.exp(-ll / len(toks))


def shingles(text: str, k: int = 5) -> set[str]:
    t = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if len(t) < k:
        return {t} if t else set()
    return {t[i : i + k] for i in range(len(t) - k + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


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
    write_jsonl(run_dir / "loaded.jsonl", docs)
    ref = Counter(_TOKEN.findall(PROOF_SEED))

    logger.info("=== Stage 2-5: Filter pipeline ===")
    surviving = []
    for d in docs:
        text = d.get("text") or ""
        domain = d.get("domain") or ""
        latex = has_latex(text)
        ms = math_score(text)
        thr = config.math_threshold_latex if latex else config.math_threshold_plain
        ppl = unigram_ppl(text, ref)
        decision = "keep"
        reason = ""
        if not latex and ms < 0.05 and "math" not in text.lower():
            # prefilter: no math markers and tiny score
            if ms < thr * 0.1:
                decision, reason = "drop", "prefilter_no_math"
        if decision == "keep" and ms < thr:
            decision, reason = "drop", f"math_score<{thr}"
        if decision == "keep" and ppl > config.ppl_threshold:
            decision, reason = "drop", f"ppl>{config.ppl_threshold}"
        if decision == "keep" and domain in BLACKLIST_DOMAINS:
            decision, reason = "drop", "domain_blacklist"
        row = {**d, "has_latex": latex, "math_score": ms, "ppl": ppl, "decision": decision, "reason": reason}
        append_jsonl(run_dir / "filter_decisions.jsonl", row)
        logger.info("%s decision=%s ms=%.3f ppl=%.2f %s", d["id"], decision, ms, ppl, reason)
        if decision == "keep":
            surviving.append(row)

    logger.info("=== Stage 6: Near-dup ===")
    kept = []
    kept_shingles: list[set[str]] = []
    for r in surviving:
        sh = shingles(r.get("text", ""))
        dup = False
        for prev in kept_shingles:
            if jaccard(sh, prev) >= config.dedup_jaccard:
                dup = True
                break
        if dup:
            append_jsonl(run_dir / "filtered.jsonl", {**r, "decision": "drop", "reason": "near_dup"})
            logger.info("DROP %s near_dup", r["id"])
        else:
            kept.append(r)
            kept_shingles.append(sh)
            append_jsonl(run_dir / "kept.jsonl", r)
            logger.info("KEEP %s", r["id"])

    write_json(run_dir / "run_summary.json", {"docs": len(docs), "kept": len(kept), "artifacts": ["loaded.jsonl", "filter_decisions.jsonl", "kept.jsonl", "filtered.jsonl", "run.log"]})
    logger.info("done kept=%d run_dir=%s", len(kept), run_dir)
    if not kept:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
