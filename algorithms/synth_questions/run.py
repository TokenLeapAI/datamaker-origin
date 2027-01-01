#!/usr/bin/env python3
"""SynthQuestions: attributed grounding instruction synthesis (minimal quick run)."""

from __future__ import annotations

import argparse
import json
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
from lib.io_utils import fill, load_jsonl, load_prompt, write_json, write_jsonl
from lib.parse import extract_json, jaccard, tokens, total_score
from common_lib.llm import make_client

logger = logging.getLogger(__name__)
UNSAFE = ("bomb", "suicide", "kill yourself")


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
        if print_llm_io:
            print(f"=== LLM {name} prompt ===\n{prompt}\n=== LLM {name} response ===\n{raw}\n")
            logger.debug("LLM %s prompt:\n%s", name, prompt)
            logger.debug("LLM %s response:\n%s", name, raw)
        return raw
    raise RuntimeError(f"{name} failed: {last}")


def retrieve(keywords: list[str], docs: list[dict]) -> dict:
    query = set()
    for word in keywords:
        query |= tokens(str(word))
    best, best_score = docs[0], -1.0
    for doc in docs:
        score = len(query & tokens(doc["document"]))
        if score > best_score:
            best, best_score = doc, score
    return best


def unsafe(text: str) -> bool:
    lower = text.lower()
    return any(term in lower for term in UNSAFE)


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
    prompts = {name: load_prompt(_PROJECT, name) for name in ("keywords.txt", "score.txt", "grounding.txt", "generate.txt")}

    def llm(prompt: str, name: str) -> str:
        return chat(client, prompt, config.model, config.temperature, config.max_tokens, config.reasoning, args.print_llm_io, name)

    logger.info("=== Stage 1: Load ===")
    seeds = load_jsonl(config.seeds)
    docs = load_jsonl(config.docs)
    write_jsonl(run_dir / "loaded_seeds.jsonl", seeds)
    write_jsonl(run_dir / "loaded_docs.jsonl", docs)
    logger.info("loaded seeds=%d docs=%d", len(seeds), len(docs))

    logger.info("=== Stage 2: Seed dedup ===")
    deduped, seen = [], []
    for row in seeds:
        prompt = row["prompt"].strip()
        if any(prompt.lower() == prev.lower() or jaccard(prompt, prev) >= config.dedup_jaccard for prev in seen):
            logger.info("drop duplicate %s", row["id"])
            continue
        seen.append(prompt)
        deduped.append(row)
    write_jsonl(run_dir / "seed_dedup.jsonl", deduped)

    logger.info("=== Stage 3: Seed scoring ===")
    seed_scores, seeds_kept = [], []
    for row in deduped:
        raw = llm(fill(prompts["score.txt"], prompt=row["prompt"]), f"seed_score:{row['id']}")
        try:
            scores = extract_json(raw)
            total = total_score(scores) if isinstance(scores, dict) else 0
        except Exception as exc:  # noqa: BLE001
            logger.warning("seed score parse failed %s: %s", row["id"], exc)
            scores, total = {}, 0
        item = dict(row)
        item["prompt_scores"] = scores
        item["prompt_total_score"] = total
        seed_scores.append(item)
        if total >= config.seed_keep_min and not unsafe(row["prompt"]):
            seeds_kept.append(item)
            logger.info("keep seed %s score=%d", row["id"], total)
        else:
            logger.info("drop seed %s score=%d", row["id"], total)
    write_jsonl(run_dir / "seed_scores.jsonl", seed_scores)
    write_jsonl(run_dir / "seeds_kept.jsonl", seeds_kept)

    logger.info("=== Stage 4: Keyword extraction ===")
    keyed = []
    for row in seeds_kept:
        raw = llm(fill(prompts["keywords.txt"], prompt=row["prompt"]), f"keywords:{row['id']}")
        try:
            parsed = extract_json(raw)
            keywords = parsed.get("keywords", []) if isinstance(parsed, dict) else []
        except Exception as exc:  # noqa: BLE001
            logger.warning("keyword parse failed %s: %s", row["id"], exc)
            keywords = list(tokens(row["prompt"]))[:5]
        item = dict(row)
        item["keywords"] = keywords
        keyed.append(item)
        logger.info("keywords %s %s", row["id"], keywords)
    write_jsonl(run_dir / "keywords.jsonl", keyed)

    logger.info("=== Stage 5: Document retrieval ===")
    retrieved = []
    for row in keyed:
        doc = retrieve(row.get("keywords") or [], docs)
        item = dict(row)
        item["document"] = doc["document"]
        item["doc_id"] = doc["id"]
        retrieved.append(item)
        logger.info("retrieve %s -> %s", row["id"], doc["id"])
    write_jsonl(run_dir / "retrieved.jsonl", retrieved)

    logger.info("=== Stage 6: Attributed grounding ===")
    grounded = []
    for row in retrieved:
        raw = llm(fill(prompts["grounding.txt"], document=row["document"], query=row["prompt"]), f"ground:{row['id']}")
        try:
            parsed = extract_json(raw)
        except Exception as exc:  # noqa: BLE001
            logger.warning("ground parse failed %s: %s", row["id"], exc)
            parsed = {"scene": raw.strip(), "query_compositions": {}}
        item = dict(row)
        item["grounding"] = {
            "document": row["document"],
            "scene": parsed.get("scene", ""),
            "query_compositions": parsed.get("query_compositions", {}),
        }
        grounded.append(item)
        logger.info("grounded %s", row["id"])
    write_jsonl(run_dir / "grounded.jsonl", grounded)

    logger.info("=== Stage 7: Query generation ===")
    demos = grounded[: config.n_demos] or grounded
    demo_blocks = []
    for demo in demos:
        comps = demo["grounding"].get("query_compositions") or {}
        comp_txt = "\n".join(f"{k}: {v}" for k, v in comps.items())
        demo_blocks.append(
            f"<document>\n{demo['document']}\n</document>\n<scene>\n{demo['grounding'].get('scene','')}\n</scene>\n"
            f"<query_compositions>\n{comp_txt}\n</query_compositions>\n<query>\n{demo['prompt']}\n</query>"
        )
    demo_str = "\n\n".join(demo_blocks)
    synth = []
    for doc in docs:
        raw = llm(fill(prompts["generate.txt"], demos=demo_str, document=doc["document"]), f"generate:{doc['id']}")
        try:
            parsed = extract_json(raw)
        except Exception as exc:  # noqa: BLE001
            logger.warning("generate parse failed %s: %s", doc["id"], exc)
            parsed = {}
        query = ""
        if isinstance(parsed, dict):
            query = str(parsed.get("query") or parsed.get("prompt") or "").strip()
        if not query:
            continue
        synth.append(
            {
                "id": f"synth-{doc['id']}",
                "document": doc["document"],
                "scene": parsed.get("scene", ""),
                "query_compositions": parsed.get("query_compositions", {}),
                "prompt": query,
            }
        )
        logger.info("synth %s: %s", doc["id"], query[:120])
    write_jsonl(run_dir / "synth_raw.jsonl", synth)

    logger.info("=== Stage 8: Synth scoring ===")
    scored, kept = [], []
    for row in synth:
        raw = llm(fill(prompts["score.txt"], prompt=row["prompt"]), f"synth_score:{row['id']}")
        try:
            scores = extract_json(raw)
            total = total_score(scores) if isinstance(scores, dict) else 0
        except Exception as exc:  # noqa: BLE001
            logger.warning("synth score parse failed %s: %s", row["id"], exc)
            scores, total = {}, 0
        item = dict(row)
        item["prompt_scores"] = scores
        item["prompt_total_score"] = total
        scored.append(item)
        if total >= config.synth_keep_min and not unsafe(row["prompt"]):
            kept.append(item)
            logger.info("keep synth %s score=%d", row["id"], total)
        else:
            logger.info("drop synth %s score=%d", row["id"], total)
    write_jsonl(run_dir / "synth_scores.jsonl", scored)
    write_jsonl(run_dir / "synth_kept.jsonl", kept)

    logger.info("=== Stage 9: Topic diversity ===")
    by_topic: dict[str, dict] = {}
    for row in kept:
        words = list(tokens(row["prompt"]))
        topic = words[0] if words else "misc"
        raw = llm(fill(prompts["keywords.txt"], prompt=row["prompt"]), f"topic:{row['id']}")
        try:
            parsed = extract_json(raw)
            kws = parsed.get("keywords", []) if isinstance(parsed, dict) else []
            if kws:
                topic = str(kws[0]).lower()
        except Exception as exc:  # noqa: BLE001
            logger.warning("topic parse failed %s: %s", row["id"], exc)
        item = dict(row)
        item["topic"] = topic
        prev = by_topic.get(topic)
        if prev is None or item["prompt_total_score"] > prev["prompt_total_score"]:
            by_topic[topic] = item
            logger.info("topic %s keep %s", topic, row["id"])
    final = list(by_topic.values())
    write_jsonl(run_dir / "final.jsonl", final)
    write_json(
        run_dir / "run_summary.json",
        {
            "seeds": len(seeds),
            "deduped": len(deduped),
            "seeds_kept": len(seeds_kept),
            "grounded": len(grounded),
            "synth": len(synth),
            "kept": len(kept),
            "final": len(final),
            "model": config.model,
            "artifacts": [
                "loaded_seeds.jsonl",
                "loaded_docs.jsonl",
                "seed_dedup.jsonl",
                "seed_scores.jsonl",
                "seeds_kept.jsonl",
                "keywords.jsonl",
                "retrieved.jsonl",
                "grounded.jsonl",
                "synth_raw.jsonl",
                "synth_scores.jsonl",
                "synth_kept.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final), run_dir)


if __name__ == "__main__":
    main()
