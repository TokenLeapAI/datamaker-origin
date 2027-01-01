#!/usr/bin/env python3
"""MIMG / LongMIT: multi-agent long-context multi-hop instruction synthesis."""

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
from lib.graph import aggregate_path, embed_docs, knn_graph, question_sim
from lib.io_utils import fill, load_jsonl, load_prompt, write_json, write_jsonl
from lib.parse import parse_merged, parse_question_list, parse_ref_score, parse_score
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
    random.seed(config.seed)
    stamp = datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S")
    run_dir = config.output_dir / stamp
    bind_run_output_dir(config, run_dir)
    setup_logging(config)
    client = make_client()

    def ask(prompt, name):
        return chat(
            client,
            prompt,
            config.model,
            config.temperature,
            config.max_tokens,
            config.reasoning,
            args.print_llm_io,
            name,
        )

    logger.info("=== Stage 1: Load ===")
    docs = load_jsonl(config.documents)
    write_jsonl(run_dir / "loaded_docs.jsonl", docs)
    docs_by_id = {doc["id"]: doc for doc in docs}
    logger.info("docs=%d", len(docs))

    logger.info("=== Stage 2: Embed, graph, aggregate ===")
    vectors = embed_docs(docs)
    graph = knn_graph(docs, vectors, config.knn_k)
    write_json(run_dir / "graph.json", graph)
    aggregated = []
    for doc in docs[:2]:
        path_docs = aggregate_path(doc["id"], graph, docs_by_id, max_docs=3)
        aggregated.append({"start": doc["id"], "docs": path_docs})
        logger.info("path %s -> %s", doc["id"], [item["id"] for item in path_docs])
    write_jsonl(run_dir / "aggregated.jsonl", aggregated)

    logger.info("=== Stage 3: Extract single-hop questions ===")
    raw_questions = []
    extract_prompt = load_prompt(_PROJECT, "extract.txt")
    for doc in docs:
        raw = ask(fill(extract_prompt, chunk=doc["content"], max_questions=config.max_questions), f"extract:{doc['id']}")
        questions = parse_question_list(raw, config.max_questions)
        for question in questions:
            raw_questions.append({"id": f"q{len(raw_questions)+1}", "doc_id": doc["id"], "question": question})
        logger.info("extract %s -> %d", doc["id"], len(questions))
    write_jsonl(run_dir / "questions_raw.jsonl", raw_questions)

    logger.info("=== Stage 4: Referential filter ===")
    filtered = []
    filter_prompt = load_prompt(_PROJECT, "filter_ref.txt")
    for item in raw_questions:
        raw = ask(fill(filter_prompt, question=item["question"]), f"filter:{item['id']}")
        ref = parse_ref_score(raw)
        keep = ref == 0
        row = {**item, "ref_score": ref, "keep": keep, "filter_raw": raw}
        if keep:
            filtered.append(row)
        logger.info("filter %s keep=%s", item["id"], keep)
    write_jsonl(run_dir / "questions_filtered.jsonl", filtered)

    logger.info("=== Stage 5: Answer and simplify ===")
    singlehop = []
    answer_prompt = load_prompt(_PROJECT, "answer.txt")
    simplify_prompt = load_prompt(_PROJECT, "simplify.txt")
    for item in filtered:
        chunk = docs_by_id[item["doc_id"]]["content"]
        answer = ask(fill(answer_prompt, chunk=chunk, question=item["question"]), f"answer:{item['id']}").strip()
        simple = ask(fill(simplify_prompt, q=item["question"], a=answer), f"simplify:{item['id']}").strip()
        singlehop.append({**item, "answer": answer, "short_answer": simple, "chunk": chunk})
        logger.info("answered %s", item["id"])
    write_jsonl(run_dir / "singlehop.jsonl", singlehop)

    logger.info("=== Stage 6: Verify single-hop ===")
    verified = []
    verify_prompt = load_prompt(_PROJECT, "verify.txt")
    for item in singlehop:
        raw = ask(
            fill(verify_prompt, chunk=item["chunk"], question=item["question"], answer=item["answer"]),
            f"verify:{item['id']}",
        )
        score = parse_score(raw)
        row = {**item, "score": score, "keep": score >= config.verify_threshold}
        if row["keep"]:
            verified.append(row)
        logger.info("verify %s score=%.2f keep=%s", item["id"], score, row["keep"])
    write_jsonl(run_dir / "singlehop_verified.jsonl", verified)

    logger.info("=== Stage 7: Sample pairs ===")
    pairs = []
    by_doc = {}
    for item in verified:
        by_doc.setdefault(item["doc_id"], []).append(item)
    for doc_id, items in by_doc.items():
        if len(items) >= 2:
            pairs.append({"type": "intra_doc", "left": items[0], "right": items[1]})
    if len(verified) >= 2:
        left = verified[0]
        right = max(verified[1:], key=lambda item: question_sim(left["question"], item["question"]) if item["doc_id"] != left["doc_id"] else -1)
        if right["doc_id"] != left["doc_id"]:
            pairs.append({"type": "inter_doc", "left": left, "right": right})
    write_jsonl(
        run_dir / "sampled_pairs.jsonl",
        [{"type": pair["type"], "left_id": pair["left"]["id"], "right_id": pair["right"]["id"]} for pair in pairs],
    )
    logger.info("pairs=%d", len(pairs))

    logger.info("=== Stage 8: Merge multi-hop ===")
    merged_rows = []
    merge_prompt = load_prompt(_PROJECT, "merge.txt")
    for idx, pair in enumerate(pairs, start=1):
        qa1 = {"question": pair["left"]["question"], "answer": pair["left"]["answer"]}
        qa2 = {"question": pair["right"]["question"], "answer": pair["right"]["answer"]}
        raw = ask(fill(merge_prompt, qa1=qa1, qa2=qa2), f"merge:{idx}")
        parsed = parse_merged(raw)
        if not parsed:
            logger.warning("merge %d parse failed", idx)
            continue
        docs_used = []
        for doc_id in (pair["left"]["doc_id"], pair["right"]["doc_id"]):
            if doc_id not in docs_used:
                docs_used.append(doc_id)
        merged_rows.append(
            {
                "id": f"m{idx}",
                "type": pair["type"],
                "question": parsed["question"],
                "answer": parsed["answer"],
                "docs": docs_used,
                "hops": 2,
                "merge_raw": raw,
            }
        )
    write_jsonl(run_dir / "multihop_raw.jsonl", merged_rows)

    logger.info("=== Stage 9: Verify multi-hop and export ===")
    final = []
    for item in merged_rows:
        chunk = "\n\n".join(docs_by_id[doc_id]["content"] for doc_id in item["docs"])
        raw = ask(fill(verify_prompt, chunk=chunk, question=item["question"], answer=item["answer"]), f"verify:{item['id']}")
        score = parse_score(raw)
        if score < config.verify_threshold:
            logger.info("drop %s score=%.2f", item["id"], score)
            continue
        prompt = (
            "Answer the question based on the given passages.\n\nThe following are given passages.\n"
            + "\n".join(f"Passage {i}:\n{docs_by_id[doc_id]['content']}" for i, doc_id in enumerate(item["docs"], start=1))
            + f"\n\nAnswer the question based on the given passages and provide a complete reasoning process.\nQuestion:{item['question']}\nAnswer:"
        )
        final.append({**item, "score": score, "prompt": prompt, "output": item["answer"]})
        logger.info("keep %s score=%.2f", item["id"], score)
    if not final and verified:
        item = verified[0]
        final.append(
            {
                "id": item["id"],
                "type": "single_hop_fallback",
                "question": item["question"],
                "answer": item["answer"],
                "docs": [item["doc_id"]],
                "hops": 1,
                "score": item["score"],
                "prompt": item["question"],
                "output": item["short_answer"],
            }
        )
        logger.warning("no multi-hop kept; exported one verified single-hop fallback")
    write_jsonl(run_dir / "final.jsonl", final)
    write_json(
        run_dir / "run_summary.json",
        {
            "docs": len(docs),
            "raw_questions": len(raw_questions),
            "filtered": len(filtered),
            "verified_singlehop": len(verified),
            "pairs": len(pairs),
            "merged": len(merged_rows),
            "final": len(final),
            "model": config.model,
        },
    )
    logger.info("final=%d", len(final))


if __name__ == "__main__":
    main()
