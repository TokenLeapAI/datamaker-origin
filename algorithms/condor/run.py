#!/usr/bin/env python3
"""Condor: World Knowledge Tree SFT synthesis with self-reflection refinement."""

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
from lib.parse import TASKS, parse_between, parse_list, parse_questions
from common_lib.llm import make_client

logger = logging.getLogger(__name__)

EXAMPLES = {
    "Daily Chat": "- How was your weekend?\n- Any dinner recommendations nearby?",
    "Creation": "- Write a short poem about rain.\n- Draft a product blurb for a ceramic mug.",
}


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

    def ask(prompt, name, temperature=None, max_tokens=None):
        return chat(
            client,
            prompt,
            config.model,
            config.temperature if temperature is None else temperature,
            config.max_tokens if max_tokens is None else max_tokens,
            config.reasoning,
            args.print_llm_io,
            name,
        )

    logger.info("=== Stage 1: Load social tags ===")
    social = load_jsonl(config.social_tags)
    write_jsonl(run_dir / "loaded_social_tags.jsonl", social)
    logger.info("social tags=%d", len(social))

    logger.info("=== Stage 2: World Knowledge Tree ===")
    roots_raw = ask(fill(load_prompt(_PROJECT, "roots.txt"), n_roots=config.n_roots), "roots")
    roots = parse_list(roots_raw)[: config.n_roots] or ["Education", "Entertainment"]
    tree = {root: [] for root in roots}
    tags = [{"path": root, "theme": root, "source": "generated", "depth": 1} for root in roots]
    if config.max_depth >= 2:
        for root in roots:
            raw = ask(fill(load_prompt(_PROJECT, "expand.txt"), topic=root), f"expand:{root}")
            children = parse_list(raw)[:2]
            tree[root] = children
            for child in children:
                tags.append({"path": f"{root}-{child}", "theme": child, "source": "generated", "depth": 2})
            logger.info("expanded %s -> %s", root, children)
    for item in social:
        tags.append({**item, "depth": item.get("path", "").count("-") + 1})
    write_json(run_dir / "tree.json", {"roots": roots, "tree": tree, "social": social})
    write_jsonl(run_dir / "tags.jsonl", tags)
    leaves = [item for item in tags if item.get("depth", 1) >= 2] or tags
    random.shuffle(leaves)
    leaves = leaves[: config.n_leaves]
    logger.info("tags=%d leaves=%d", len(tags), len(leaves))

    logger.info("=== Stage 3: Question synthesis ===")
    questions = []
    q_prompt = load_prompt(_PROJECT, "question.txt")
    for leaf in leaves:
        for task in config.tasks:
            domain = f"{task}: {TASKS.get(task, task)}"
            raw = ask(
                fill(
                    q_prompt,
                    domain=domain,
                    theme=leaf["theme"],
                    examples=EXAMPLES.get(task, "- Give a helpful answer about this theme."),
                ),
                f"question:{leaf['theme']}:{task}",
            )
            parsed = parse_questions(raw)
            for item in parsed:
                questions.append(
                    {
                        "id": f"q{len(questions)+1}",
                        "theme": leaf["theme"],
                        "path": leaf["path"],
                        "task": task,
                        "difficulty": item["difficulty"],
                        "instruction": item["question"],
                    }
                )
            logger.info("questions %s/%s -> %d", leaf["theme"], task, len(parsed))
    write_jsonl(run_dir / "questions.jsonl", questions)

    logger.info("=== Stage 4: Void responses ===")
    void_rows = []
    a_prompt = load_prompt(_PROJECT, "answer.txt")
    for item in questions:
        raw = ask(fill(a_prompt, question=item["instruction"]), f"answer:{item['id']}")
        row = dict(item)
        row["void_output"] = raw.strip()
        void_rows.append(row)
        logger.info("void %s chars=%d", item["id"], len(row["void_output"]))
    write_jsonl(run_dir / "void.jsonl", void_rows)

    logger.info("=== Stage 5: Critique and refine ===")
    critiques = []
    refined = []
    c_prompt = load_prompt(_PROJECT, "critique.txt")
    r_prompt = load_prompt(_PROJECT, "refine.txt")
    for item in void_rows:
        critique = ask(
            fill(c_prompt, question=item["instruction"], answer=item["void_output"]),
            f"critique:{item['id']}",
        )
        critiques.append({"id": item["id"], "critique": critique})
        improved = ask(
            fill(r_prompt, question=item["instruction"], answer=item["void_output"], critique=critique),
            f"refine:{item['id']}",
        )
        row = dict(item)
        row["critique"] = parse_between(critique, "[Critique Start]", "[Critique End]")
        row["output"] = parse_between(improved, "[Improved Answer Start]", "[Improved Answer End]")
        refined.append(row)
        logger.info("refined %s chars=%d", item["id"], len(row["output"]))
    write_jsonl(run_dir / "critiques.jsonl", critiques)
    write_jsonl(run_dir / "refined.jsonl", refined)

    logger.info("=== Stage 6: Export ===")
    write_jsonl(run_dir / "final.jsonl", refined)
    summary = {
        "tags": len(tags),
        "leaves": len(leaves),
        "questions": len(questions),
        "void": len(void_rows),
        "final": len(refined),
        "tasks": config.tasks,
        "model": config.model,
        "artifacts": [
            "loaded_social_tags.jsonl",
            "tree.json",
            "tags.jsonl",
            "questions.jsonl",
            "void.jsonl",
            "critiques.jsonl",
            "refined.jsonl",
            "final.jsonl",
        ],
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("final=%d", summary["final"])


if __name__ == "__main__":
    main()
