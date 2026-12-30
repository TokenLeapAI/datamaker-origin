#!/usr/bin/env python3
"""Llama-3-SynE: topic labeling, scientific/code QA synthesis, and CPT mixture assembly."""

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
from lib.io_utils import fill, load_jsonl, load_prompt, write_json, write_jsonl
from lib.parse import parse_qa, parse_topic, token_count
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


def sample_mix(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    if not rows:
        return []
    if len(rows) >= n:
        return rng.sample(rows, n)
    out = list(rows)
    while len(out) < n:
        out.append(rng.choice(rows))
    return out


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
    rng = random.Random(config.seed)
    client = make_client()
    topic_list = [line.strip() for line in config.topics.read_text(encoding="utf-8").splitlines() if line.strip()]
    prompts = {name: load_prompt(_PROJECT, name) for name in ("topic.txt", "science_qa.txt", "code_qa.txt")}

    logger.info("=== Stage 1: Load ===")
    docs = load_jsonl(config.docs)
    demos = load_jsonl(config.demos)
    write_jsonl(run_dir / "loaded_docs.jsonl", docs)
    logger.info("loaded %d docs and %d code demos", len(docs), len(demos))

    logger.info("=== Stage 2: Filter ===")
    filtered = []
    for row in docs:
        if token_count(row.get("text", "")) < config.min_tokens:
            logger.info("drop short %s", row["id"])
            continue
        filtered.append(row)
    write_jsonl(run_dir / "filtered.jsonl", filtered)

    logger.info("=== Stage 3: Topic classification ===")
    labeled = []
    for row in filtered:
        raw = chat(
            client,
            fill(prompts["topic.txt"], topics=", ".join(topic_list), lang=row.get("lang", "en"), text=row["text"]),
            config.model,
            0.0,
            64,
            config.reasoning,
            args.print_llm_io,
            f"topic:{row['id']}",
        )
        item = dict(row)
        item["topic"] = parse_topic(raw, topic_list)
        item["topic_raw"] = raw
        labeled.append(item)
        logger.info("topic %s -> %s", row["id"], item["topic"])
    write_jsonl(run_dir / "topics.jsonl", labeled)

    logger.info("=== Stage 4: Science QA synthesis ===")
    science_raw = []
    for row in labeled:
        if row.get("kind") != "science":
            continue
        raw = chat(
            client,
            fill(prompts["science_qa.txt"], discipline=row.get("discipline", row["topic"]), snippet=row["text"]),
            config.model,
            config.temperature,
            config.max_tokens,
            config.reasoning,
            args.print_llm_io,
            f"science:{row['id']}",
        )
        science_raw.append({"id": row["id"], "discipline": row.get("discipline"), "raw": raw})
    write_jsonl(run_dir / "science_qa_raw.jsonl", science_raw)

    logger.info("=== Stage 5: Code QA synthesis ===")
    demo_text = "\n\n".join(f"Problem: {d['problem']}\nSolution: {d['solution']}" for d in demos)
    code_raw_text = chat(
        client,
        fill(prompts["code_qa.txt"], demos=demo_text),
        config.model,
        config.temperature,
        config.max_tokens,
        config.reasoning,
        args.print_llm_io,
        "code:icl",
    )
    write_jsonl(run_dir / "code_qa_raw.jsonl", [{"id": "code-synth-1", "raw": code_raw_text}])

    logger.info("=== Stage 6: Parse and concatenate synthetic QA ===")
    synthetic = []
    for row in science_raw:
        problem, solution = parse_qa(row["raw"])
        synthetic.append(
            {
                "id": f"{row['id']}-qa",
                "kind": "science_qa",
                "problem": problem,
                "solution": solution,
                "text": f"[Problem]\n{problem}\n[Solution]\n{solution}",
            }
        )
    problem, solution = parse_qa(code_raw_text)
    synthetic.append(
        {
            "id": "code-synth-1",
            "kind": "code_qa",
            "problem": problem,
            "solution": solution,
            "text": f"[Problem]\n{problem}\n[Solution]\n{solution}",
        }
    )
    write_jsonl(run_dir / "synthetic.jsonl", synthetic)

    logger.info("=== Stage 7: Curriculum, mixture, assemble ===")
    curriculum = sorted(labeled, key=lambda r: float(r.get("ppl_proxy", token_count(r["text"]))))
    write_jsonl(run_dir / "curriculum.jsonl", curriculum)

    topic_stats = {}
    for row in labeled:
        topic_stats.setdefault(row["topic"], {"ppl_before": [], "ppl_after": []})
        topic_stats[row["topic"]]["ppl_before"].append(float(row.get("ppl_before", 10)))
        topic_stats[row["topic"]]["ppl_after"].append(float(row.get("ppl_after", 9)))
    deltas = {}
    for topic, vals in topic_stats.items():
        before = sum(vals["ppl_before"]) / len(vals["ppl_before"])
        after = sum(vals["ppl_after"]) / len(vals["ppl_after"])
        deltas[topic] = after - before
    max_abs = max((abs(v) for v in deltas.values()), default=1.0) or 1.0
    weights = {t: 1.0 for t in topic_stats}
    updated = {}
    for topic, delta in deltas.items():
        fi = 1 + config.alpha * (delta / max_abs)
        updated[topic] = weights[topic] * fi
    z = sum(updated.values()) or 1.0
    updated = {k: v / z for k, v in updated.items()}

    cn = [r for r in labeled if r.get("lang") == "zh"]
    en = [r for r in labeled if r.get("lang") == "en" and r.get("kind") != "science"]
    bilingual = sample_mix(cn, 1, rng) + sample_mix(en, 4, rng)
    synth_stage = sample_mix(cn, 1, rng) + sample_mix(en, 7, rng) + sample_mix(synthetic, 2, rng)
    plan = {
        "bilingual_ratio": "1:4 Chinese:English",
        "synthetic_ratio": "1:7:2 Chinese:English:Synthetic",
        "alpha": config.alpha,
        "topic_deltas": deltas,
        "updated_topic_weights": updated,
        "curriculum_ids": [r["id"] for r in curriculum],
    }
    write_json(run_dir / "mixture_plan.json", plan)

    final = []
    for row in bilingual:
        final.append({"id": row["id"], "stage": "bilingual", "lang": row.get("lang"), "topic": row.get("topic"), "text": row["text"]})
    for row in synth_stage:
        final.append(
            {
                "id": row["id"] + ("-mix" if "stage" not in row else ""),
                "stage": "synthetic",
                "lang": row.get("lang", "en"),
                "topic": row.get("topic", row.get("kind")),
                "text": row["text"],
            }
        )
    write_jsonl(run_dir / "final.jsonl", final)
    write_json(
        run_dir / "run_summary.json",
        {
            "loaded": len(docs),
            "filtered": len(filtered),
            "labeled": len(labeled),
            "synthetic": len(synthetic),
            "final": len(final),
            "model": config.model,
            "artifacts": [
                "loaded_docs.jsonl",
                "filtered.jsonl",
                "topics.jsonl",
                "science_qa_raw.jsonl",
                "code_qa_raw.jsonl",
                "synthetic.jsonl",
                "curriculum.jsonl",
                "mixture_plan.json",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final), run_dir)


if __name__ == "__main__":
    main()
