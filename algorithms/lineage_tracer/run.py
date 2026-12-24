#!/usr/bin/env python3
"""Lineage tracer: reconstruct dataset provenance then sample leaf instructions."""

from __future__ import annotations

import argparse
import logging
import sys
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.textops import (
    canonicalize,
    clean_docs,
    is_englishish,
    jaccard,
    looks_like_model,
    ngrams,
    parse_traces,
    year_of,
)
from common_lib.llm import make_client

logger = logging.getLogger(__name__)
_ATTEMPTS = 2
KEEP_DOMAINS = {"General", "Math", "Code", "Science"}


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
    extra_body = {"reasoning": {"effort": str(reasoning)}} if reasoning else None
    for attempt in range(1, _ATTEMPTS + 1):
        if print_llm_io:
            logger.info("=== %s PROMPT BEGIN ===\n%s\n=== %s PROMPT END ===", name.upper(), prompt, name.upper())
        try:
            kwargs = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": temperature, "max_tokens": max_tokens}
            if extra_body:
                kwargs["extra_body"] = extra_body
            resp = client.chat.completions.create(**kwargs)
            raw = (resp.choices[0].message.content or "") if resp.choices else ""
        except Exception as exc:  # noqa: BLE001
            last = exc
            logger.warning("%s fail %d: %s", name, attempt, exc)
            continue
        if not isinstance(raw, str):
            raw = str(raw)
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
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    config = bind_run_output_dir(config, run_dir)
    setup_logging(config)
    client = make_client()

    logger.info("=== Stage 1: Load ===")
    datasets = load_jsonl(config.datasets)
    samples = load_jsonl(config.samples)
    write_jsonl(run_dir / "loaded_datasets.jsonl", datasets)
    write_jsonl(run_dir / "loaded_samples.jsonl", samples)
    catalog = {canonicalize(row["id"]): dict(row, id=canonicalize(row["id"])) for row in datasets}
    logger.info("datasets=%d samples=%d", len(datasets), len(samples))

    logger.info("=== Stage 2: Candidate validation ===")
    queue = deque()
    seen = set()
    validated = []
    rejected = []
    for row in datasets:
        cid = canonicalize(row["id"])
        if cid in seen:
            rejected.append({"id": cid, "reason": "duplicate"})
            continue
        seen.add(cid)
        if not row.get("available", True):
            rejected.append({"id": cid, "reason": "unavailable"})
            continue
        if year_of(row.get("release_date", "")) and year_of(row.get("release_date", "")) < config.min_year:
            rejected.append({"id": cid, "reason": "pre-2020"})
            logger.info("drop %s pre-%d", cid, config.min_year)
            continue
        item = dict(catalog[cid])
        validated.append(item)
        queue.append(cid)
    write_jsonl(run_dir / "validated.jsonl", validated)
    write_jsonl(run_dir / "rejected.jsonl", rejected)
    logger.info("validated=%d rejected=%d", len(validated), len(rejected))

    logger.info("=== Stage 3: Clean documentation ===")
    cleaned = []
    for row in validated:
        cleaned.append({"id": row["id"], "docs": clean_docs(row.get("docs", ""))})
    write_jsonl(run_dir / "cleaned_docs.jsonl", cleaned)
    docs_by_id = {row["id"]: row["docs"] for row in cleaned}

    logger.info("=== Stage 4-5: Trace, aggregate, expand ===")
    prompt_t = load_text_prompt(config.project_root, "trace")
    processed = set()
    raw_traces = []
    edges = []
    nodes = {}
    depth = {cid: 0 for cid in queue}
    while queue:
        cid = queue.popleft()
        if cid in processed:
            continue
        processed.add(cid)
        meta = catalog.get(cid) or {"id": cid, "name": cid, "release_date": "2021-01", "domain": "General", "docs": cid}
        catalog[cid] = meta
        docs = docs_by_id.get(cid) or clean_docs(meta.get("docs", cid))
        prompt = fill(prompt_t, dataset_id=cid, docs=docs)
        try:
            raw = chat(client, prompt=prompt, name=f"trace_{cid}", model=config.model, temperature=config.temperature, max_tokens=config.max_tokens, reasoning=config.reasoning, print_llm_io=args.print_llm_io)
            traces = parse_traces(raw)
        except Exception as exc:  # noqa: BLE001
            logger.warning("trace fail %s: %s", cid, exc)
            traces = []
            raw = ""
        raw_traces.append({"id": cid, "raw": raw, "parsed": traces})
        logger.info("traced %s sources=%d", cid, len(traces))
        kept_sources = []
        for tr in traces:
            src = canonicalize(tr["source"])
            if looks_like_model(src) and src not in catalog:
                logger.info("skip model source %s for %s", src, cid)
                continue
            if tr["confidence"] < config.confidence_threshold:
                logger.info("low-conf %s -> %s c=%.2f", src, cid, tr["confidence"])
                continue
            src_meta = catalog.get(src)
            if src_meta and year_of(src_meta.get("release_date", "")) and year_of(meta.get("release_date", "")):
                if year_of(src_meta["release_date"]) > year_of(meta["release_date"]):
                    logger.info("anachronistic edge %s -> %s", src, cid)
                    continue
            edge = {"source": src, "target": cid, **tr, "source": src}
            edges.append(edge)
            kept_sources.append(src)
            if src not in processed and depth.get(cid, 0) < config.max_depth:
                if src not in catalog:
                    catalog[src] = {"id": src, "name": src, "release_date": "2021-01", "domain": meta.get("domain", "General"), "docs": src, "available": True}
                queue.append(src)
                depth[src] = depth.get(cid, 0) + 1
        nodes[cid] = {
            "id": cid,
            "name": meta.get("name", cid),
            "domain": meta.get("domain", "General"),
            "release_date": meta.get("release_date"),
            "format": meta.get("format", "qa"),
            "sources": kept_sources,
        }
    write_jsonl(run_dir / "trace_raw.jsonl", raw_traces)

    in_deg = defaultdict(int)
    out_deg = defaultdict(int)
    for edge in edges:
        out_deg[edge["source"]] += 1
        in_deg[edge["target"]] += 1
    node_rows = []
    for nid, node in nodes.items():
        node_rows.append({**node, "in_degree": in_deg[nid], "out_degree": out_deg[nid], "leaf": in_deg[nid] == 0})
    write_jsonl(run_dir / "nodes.jsonl", node_rows)
    write_jsonl(run_dir / "edges.jsonl", edges)
    logger.info("nodes=%d edges=%d leaves=%d", len(node_rows), len(edges), sum(1 for n in node_rows if n["leaf"]))

    logger.info("=== Stage 6: Provenance leaf sampling ===")
    leaves = [n for n in node_rows if n["leaf"] and n["out_degree"] > 0]
    leaves.sort(key=lambda n: n["out_degree"], reverse=True)
    selected = []
    for leaf in leaves:
        if leaf.get("domain") not in KEEP_DOMAINS:
            logger.info("skip niche leaf %s domain=%s", leaf["id"], leaf.get("domain"))
            continue
        if leaf.get("format") == "non-qa":
            logger.info("skip non-QA leaf %s", leaf["id"])
            continue
        selected.append(leaf["id"])
        logger.info("select leaf %s dout=%d", leaf["id"], leaf["out_degree"])
    sampled = [row for row in samples if canonicalize(row["dataset_id"]) in set(selected)]
    write_jsonl(run_dir / "sampled.jsonl", sampled)

    filtered = []
    for row in sampled:
        text = f"{row.get('instruction','')} {row.get('input','')} {row.get('output','')}".strip()
        if not (config.min_chars <= len(text) <= config.max_chars):
            logger.info("drop length %s", row.get("id"))
            continue
        if not is_englishish(text):
            logger.info("drop lang %s", row.get("id"))
            continue
        filtered.append(row)

    exact = []
    seen_q = set()
    for row in filtered:
        key = (row.get("instruction", "").strip().lower(), row.get("input", "").strip().lower())
        if key in seen_q:
            logger.info("exact-Q dup %s", row.get("id"))
            continue
        seen_q.add(key)
        exact.append(row)

    kept = []
    grams = []
    for row in exact:
        g = ngrams(f"{row.get('instruction','')} {row.get('input','')}", config.ngram)
        if any(jaccard(g, prev) >= config.jaccard_threshold for prev in grams):
            logger.info("near-dup %s", row.get("id"))
            continue
        grams.append(g)
        kept.append(row)
    write_jsonl(run_dir / "final.jsonl", kept)
    summary = {
        "datasets": len(datasets),
        "validated": len(validated),
        "nodes": len(node_rows),
        "edges": len(edges),
        "leaves_selected": selected,
        "sampled": len(sampled),
        "final": len(kept),
        "model": config.model,
        "artifacts": ["loaded_datasets.jsonl", "validated.jsonl", "cleaned_docs.jsonl", "trace_raw.jsonl", "nodes.jsonl", "edges.jsonl", "sampled.jsonl", "final.jsonl"],
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("final=%d run_dir=%s", len(kept), run_dir)
    return 0 if kept else 1


if __name__ == "__main__":
    raise SystemExit(main())
