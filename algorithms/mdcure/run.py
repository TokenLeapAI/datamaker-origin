#!/usr/bin/env python3
"""MDCure: multi-document instruction synthesis and six-criterion filtering."""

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
from lib.md import (
    ALL_TEMPLATES,
    apply_length_direction,
    parse_instruction_answer,
    parse_scores,
    snippet_pairs,
    style_options,
    weighted_score,
)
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

    logger.info("=== Stage 1: Load clusters ===")
    clusters = load_jsonl(config.clusters)
    write_jsonl(run_dir / "loaded_clusters.jsonl", clusters)
    logger.info("clusters=%d", len(clusters))

    logger.info("=== Stage 2: Snippet pairs ===")
    pairs = []
    for cluster in clusters:
        pairs.extend(snippet_pairs(cluster))
    write_jsonl(run_dir / "snippet_pairs.jsonl", pairs)
    logger.info("pairs=%d", len(pairs))

    logger.info("=== Stage 3: Generate ===")
    selected = config.templates or ["A", "E", "G", "style"]
    unknown = [name for name in selected if name not in ALL_TEMPLATES]
    if unknown:
        raise ValueError(f"unknown templates: {unknown}")
    templates = []
    for name in selected:
        filename = "style_specific.txt" if name == "style" else f"template_{name}.txt"
        templates.append((name, load_prompt(_PROJECT, filename)))
    generated = []
    for pair in pairs:
        docs = "\n\n".join(pair["docs"])
        context_docs = "\n\n".join(f"'{doc}'" for doc in pair["docs"])
        for prompt_num, template in templates:
            extras = style_options(random) if prompt_num == "style" else {}
            prompt = fill(
                template,
                segment1=pair["segment1"],
                segment2=pair["segment2"],
                doc1=pair["doc1"],
                doc2=pair["doc2"],
                docs=docs,
                context_docs=context_docs,
                **extras,
            )
            raw = ask(prompt, f"gen:{pair['cluster_id']}:{prompt_num}")
            generated.append(
                {
                    "cluster_id": pair["cluster_id"],
                    "prompt_num": prompt_num,
                    "context": docs,
                    "raw": raw,
                }
            )
            logger.info("generated %s/%s chars=%d", pair["cluster_id"], prompt_num, len(raw))
    write_jsonl(run_dir / "generated_raw.jsonl", generated)

    logger.info("=== Stage 4: Parse ===")
    parsed = []
    for idx, row in enumerate(generated, start=1):
        instruction, answer = parse_instruction_answer(row["raw"])
        instruction = apply_length_direction(instruction, row["prompt_num"]) if instruction else ""
        keep = bool(instruction and answer) and "snippet" not in instruction.lower() and "snippet" not in answer.lower()
        item = {**row, "id": f"g{idx}", "instruction": instruction, "answer": answer, "keep": keep}
        if keep:
            parsed.append(item)
        logger.info("parse %s keep=%s", item["id"], keep)
    write_jsonl(run_dir / "parsed.jsonl", parsed)

    logger.info("=== Stage 5: Score ===")
    score_prompt = load_prompt(_PROJECT, "score.txt")
    scored = []
    for row in parsed:
        raw = ask(
            fill(score_prompt, context=row["context"], instruction=row["instruction"], answer=row["answer"]),
            f"score:{row['id']}",
        )
        six = parse_scores(raw)
        score = weighted_score(six)
        scored.append({**row, "six_scores": six, "score": score, "score_raw": raw})
        logger.info("score %s %.3f %s", row["id"], score, six)
    write_jsonl(run_dir / "scored.jsonl", scored)

    logger.info("=== Stage 6: Select and export ===")
    ranked = sorted(scored, key=lambda item: item["score"], reverse=True)
    final = ranked[: config.keep_top]
    write_jsonl(run_dir / "final.jsonl", final)
    write_json(
        run_dir / "run_summary.json",
        {
            "clusters": len(clusters),
            "pairs": len(pairs),
            "generated": len(generated),
            "parsed": len(parsed),
            "scored": len(scored),
            "final": len(final),
            "keep_top": config.keep_top,
            "model": config.model,
        },
    )
    logger.info("final=%d", len(final))


if __name__ == "__main__":
    main()
