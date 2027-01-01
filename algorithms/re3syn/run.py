#!/usr/bin/env python3
"""Re3Syn: retrieval, dependency recognition, and reorder for long-context synthesis."""

from __future__ import annotations

import argparse
import logging
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT))

from lib.config import bind_run_output_dir, load_config
from lib.io_utils import load_jsonl, write_json, write_jsonl
from lib.re3 import (
    BigramLM,
    build_neighbors,
    dependency_edges,
    greedy_similarity_search,
    pack_contexts,
    remove_cycles,
    reorder_batch,
    split_batches,
)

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    args = parser.parse_args()
    if args.print_llm_io:
        logger.info("--print-llm-io is on; Re3Syn has no LLM calls")

    config = load_config(Path(args.config))
    rng = random.Random(config.seed)
    stamp = datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S")
    run_dir = config.output_dir / stamp
    bind_run_output_dir(config, run_dir)
    setup_logging(config)

    logger.info("=== Stage 1: Load documents ===")
    docs = load_jsonl(config.documents)
    write_jsonl(run_dir / "loaded_docs.jsonl", docs)
    logger.info("docs=%d", len(docs))

    logger.info("=== Stage 2: Similarity graph ===")
    neighbors = build_neighbors(docs, config.k)
    write_json(run_dir / "similarity_graph.json", neighbors)
    logger.info("nodes=%d k=%d", len(neighbors), config.k)

    logger.info("=== Stage 3: Greedy similarity search ===")
    order = greedy_similarity_search([row["doc_id"] for row in docs], neighbors, rng)
    write_jsonl(run_dir / "similarity_sequence.jsonl", [{"rank": i, "doc_id": doc_id} for i, doc_id in enumerate(order)])
    batches = split_batches(order, config.batch_size)
    write_jsonl(
        run_dir / "batches.jsonl",
        [{"batch_id": i, "doc_ids": batch} for i, batch in enumerate(batches)],
    )
    logger.info("sequence=%s batches=%d", order, len(batches))

    logger.info("=== Stage 4: Dependency recognition ===")
    lm = BigramLM([row["text"] for row in docs])
    by_id = {row["doc_id"]: row for row in docs}
    all_pairs = []
    all_edges = []
    for batch_id, batch in enumerate(batches):
        batch_docs = [by_id[doc_id] for doc_id in batch]
        pairs, edges = dependency_edges(batch_docs, lm, config.n_chunks, config.chunk_size)
        for row in pairs:
            row["batch_id"] = batch_id
        for row in edges:
            row["batch_id"] = batch_id
        all_pairs.extend(pairs)
        all_edges.extend(edges)
        logger.info("batch=%d pairs=%d edges=%d", batch_id, len(pairs), len(edges))
    write_jsonl(run_dir / "pair_ppl.jsonl", all_pairs)
    write_jsonl(run_dir / "dependency_edges.jsonl", all_edges)

    logger.info("=== Stage 5: Dependency-based reorder ===")
    reordered = []
    for batch_id, batch in enumerate(batches):
        edges = [edge for edge in all_edges if edge["batch_id"] == batch_id]
        kept, removed = remove_cycles(batch, edges)
        new_order = reorder_batch(batch, kept)
        reordered.append(
            {
                "batch_id": batch_id,
                "input_order": batch,
                "reordered": new_order,
                "removed_cycle_edges": removed,
                "kept_edges": kept,
            }
        )
        logger.info("batch=%d reordered=%s removed=%d", batch_id, new_order, len(removed))
    write_jsonl(run_dir / "reordered_batches.jsonl", reordered)

    logger.info("=== Stage 6: Concatenate and split ===")
    texts = {row["doc_id"]: row["text"] for row in docs}
    final = []
    for item in reordered:
        final.extend(pack_contexts(item["reordered"], texts, config.context_tokens, item["batch_id"]))
    write_jsonl(run_dir / "final.jsonl", final)
    summary = {
        "docs": len(docs),
        "batches": len(batches),
        "contexts": len(final),
        "k": config.k,
        "batch_size": config.batch_size,
        "n_chunks": config.n_chunks,
        "chunk_size": config.chunk_size,
        "context_tokens": config.context_tokens,
        "artifacts": [
            "loaded_docs.jsonl",
            "similarity_graph.json",
            "similarity_sequence.jsonl",
            "batches.jsonl",
            "pair_ppl.jsonl",
            "dependency_edges.jsonl",
            "reordered_batches.jsonl",
            "final.jsonl",
        ],
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("contexts=%d run_dir=%s", len(final), run_dir)


if __name__ == "__main__":
    main()
