#!/usr/bin/env python3
"""Noise-robust neural dedup stand-in: BoW bi-encoder + LLM re-rank + union-find."""
from __future__ import annotations
import argparse, logging, re, sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]  # repo root (algorithms/<name>/..)
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))
from common_lib.llm import chat, make_client
from lib.config import bind_run_output_dir, load_config
from lib.embed import build_vocab, cosine, embed
from lib.io_utils import append_jsonl, fill, load_jsonl, load_text_prompt, write_json, write_jsonl

logger = logging.getLogger(__name__)


def setup_logging(config):
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger(); root.handlers.clear(); root.setLevel(logging.DEBUG)
    c = logging.StreamHandler(); c.setLevel(logging.INFO)
    c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")); root.addHandler(c)
    f = logging.FileHandler(config.run_log, "w", encoding="utf-8"); f.setLevel(logging.DEBUG)
    f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")); root.addHandler(f)


def parse_score(raw: str) -> float | None:
    m = re.search(r"(?i)score\s*[:=]\s*(\d+(?:\.\d+)?)", raw or "")
    if not m:
        return None
    v = float(m.group(1))
    if v > 1.0:
        v = v / 100.0 if v <= 100 else 1.0
    return max(0.0, min(1.0, v))


class UF:
    def __init__(self, ids):
        self.p = {i: i for i in ids}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--print-llm-io", action="store_true")
    args = ap.parse_args()
    config = load_config(Path(args.config))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    config = bind_run_output_dir(config, run_dir)
    setup_logging(config)
    client = make_client()
    prompt_t = load_text_prompt(config.project_root, "rerank")

    logger.info("=== Stage 1: Load ===")
    docs = load_jsonl(config.documents)
    write_jsonl(run_dir / "loaded.jsonl", docs)
    ids = [d["id"] for d in docs]
    by_id = {d["id"]: d for d in docs}
    logger.info("docs=%d", len(docs))

    logger.info("=== Stage 2: Bi-encoder (BoW stand-in) ===")
    vocab = build_vocab([d.get("text", "") for d in docs])
    vecs = {d["id"]: embed(d.get("text", ""), vocab) for d in docs}
    write_json(run_dir / "embeddings.json", {"vocab_size": len(vocab), "n": len(vecs)})
    candidates = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            a, b = ids[i], ids[j]
            sim = cosine(vecs[a], vecs[b])
            if sim >= config.bi_threshold:
                row = {"id_a": a, "id_b": b, "bi_sim": sim}
                candidates.append(row)
                append_jsonl(run_dir / "candidate_pairs.jsonl", row)
                logger.info("CAND %s-%s bi=%.3f", a, b, sim)
    logger.info("candidates=%d thr=%.2f", len(candidates), config.bi_threshold)

    logger.info("=== Stage 3: Cross-encoder re-rank (LLM) ===")
    edges = []
    for pair in candidates:
        a, b = pair["id_a"], pair["id_b"]
        raw = chat(
            client,
            prompt=fill(prompt_t, a=by_id[a].get("text", ""), b=by_id[b].get("text", "")),
            name=f"rr_{a}_{b}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        score = parse_score(raw)
        if score is None:
            score = pair["bi_sim"]
            logger.warning("parse fail %s-%s; fallback bi_sim", a, b)
        row = {**pair, "rerank_score": score}
        append_jsonl(run_dir / "rerank_scores.jsonl", row)
        logger.info("%s-%s rerank=%.3f", a, b, score)
        if score >= config.rerank_threshold:
            edges.append((a, b, score))

    logger.info("=== Stage 4: Cluster (union-find) ===")
    uf = UF(ids)
    for a, b, s in edges:
        uf.union(a, b)
        logger.info("EDGE %s-%s score=%.3f", a, b, s)
    clusters: dict[str, list[str]] = {}
    for i in ids:
        clusters.setdefault(uf.find(i), []).append(i)
    for root, members in clusters.items():
        append_jsonl(run_dir / "clusters.jsonl", {"cluster_id": root, "members": members, "size": len(members)})
        logger.info("cluster %s size=%d %s", root, len(members), members)

    logger.info("=== Stage 5: Keep one per cluster ===")
    kept, filtered = [], []
    for members in clusters.values():
        # keep first id (stable); drop rest as duplicates
        rep = sorted(members)[0]
        kept.append(by_id[rep])
        append_jsonl(run_dir / "kept.jsonl", {**by_id[rep], "cluster_members": members})
        logger.info("KEEP %s (cluster size %d)", rep, len(members))
        for m in members:
            if m != rep:
                filtered.append(m)
                append_jsonl(run_dir / "filtered.jsonl", {**by_id[m], "duplicate_of": rep})
                logger.info("DROP %s dup_of %s", m, rep)

    write_json(
        run_dir / "run_summary.json",
        {
            "docs": len(docs),
            "candidates": len(candidates),
            "edges": len(edges),
            "clusters": len(clusters),
            "kept": len(kept),
            "filtered": len(filtered),
            "bi_threshold": config.bi_threshold,
            "rerank_threshold": config.rerank_threshold,
            "artifacts": [
                "loaded.jsonl",
                "embeddings.json",
                "candidate_pairs.jsonl",
                "rerank_scores.jsonl",
                "clusters.jsonl",
                "kept.jsonl",
                "filtered.jsonl",
                "run.log",
            ],
        },
    )
    logger.info("done kept=%d run_dir=%s", len(kept), run_dir)
    if not kept:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
