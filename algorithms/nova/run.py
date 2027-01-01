#!/usr/bin/env python3
"""NOVA: familiarity + quality instruction filtering (minimal quick run)."""

from __future__ import annotations

import argparse
import logging
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.io_utils import load_jsonl, load_prompt, write_json, write_jsonl
from lib.parse import extract_response, parse_quality
from lib.score import (
    cluster_responses,
    consistency_score,
    semantic_score,
    target_matches,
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


def fill(template: str, **kwargs) -> str:
    out = template
    for key, value in kwargs.items():
        out = out.replace("{" + key + "}", str(value))
    return out


def generation_prompt(row: dict, fs_prompt: str, with_input: str, no_input: str) -> str:
    if str(row.get("input", "")).strip():
        return fill(with_input, fs_prompt=fs_prompt, instruction=row["instruction"], input=row["input"])
    return fill(no_input, fs_prompt=fs_prompt, instruction=row["instruction"])


def combine_ranks(familiarity: list[dict], quality: list[dict]) -> list[dict]:
    quality_ranks = {item["id"]: rank for rank, item in enumerate(quality, start=1)}
    combined = []
    for rank, item in enumerate(familiarity, start=1):
        quality_rank = quality_ranks[item["id"]]
        combined.append(
            {
                **item,
                "familiarity_rank": rank,
                "quality_rank": quality_rank,
                "order_index": (rank + quality_rank) / 2.0,
            }
        )
    return sorted(combined, key=lambda item: (item["order_index"], item["familiarity_rank"]))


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
    fs_prompt = load_prompt(_PROJECT, "fs_prompt.txt")
    gen_in = load_prompt(_PROJECT, "generate.txt")
    gen_no = load_prompt(_PROJECT, "generate_no_input.txt")
    quality_prompt = load_prompt(_PROJECT, "quality.txt")

    def llm(prompt: str, name: str, temperature: float | None = None) -> str:
        return chat(
            client,
            prompt,
            config.model,
            config.temperature if temperature is None else temperature,
            config.max_tokens,
            config.reasoning,
            args.print_llm_io,
            name,
        )

    logger.info("=== Stage 1: Load ===")
    rows = load_jsonl(config.data)
    write_jsonl(run_dir / "loaded.jsonl", rows)
    logger.info("loaded %d rows", len(rows))

    logger.info("=== Stage 2: Multi-sample generation ===")
    sampled = []
    for row in rows:
        prompt = generation_prompt(row, fs_prompt, gen_in, gen_no)
        responses = []
        for i in range(config.sampling_num):
            raw = llm(prompt, f"sample:{row['id']}:{i}")
            responses.append(extract_response(raw) or raw.strip())
        item = dict(row)
        item["response"] = responses
        sampled.append(item)
        logger.info("sampled %s k=%d preview=%s", row["id"], len(responses), responses[0][:80])
    write_jsonl(run_dir / "sampled.jsonl", sampled)

    logger.info("=== Stage 3: ICP ===")
    icp_rows = []
    for row in sampled:
        item = dict(row)
        item["ConScore"] = consistency_score(row["response"], config.icp_alpha)
        icp_rows.append(item)
        logger.info("icp %s ConScore=%.4f", row["id"], item["ConScore"])
    write_jsonl(run_dir / "icp.jsonl", icp_rows)

    logger.info("=== Stage 4: SEI ===")
    sei_rows = []
    for row in icp_rows:
        item = dict(row)
        clusters = cluster_responses(row["response"], config.sei_jaccard)
        matches = target_matches(row["output"], row["response"], config.sei_jaccard)
        item["cluster_ids"] = clusters
        item["matches"] = matches
        item["semantic_score"] = semantic_score(clusters, matches)
        sei_rows.append(item)
        logger.info("sei %s semantic=%.4f matches=%s", row["id"], item["semantic_score"], matches)
    write_jsonl(run_dir / "sei.jsonl", sei_rows)

    logger.info("=== Stage 5: Familiarity rank ===")
    fam_rows = []
    for row in sei_rows:
        item = dict(row)
        cons = item["ConScore"]
        # Hashed-embedding ConScore is typically negative; map back to a positive
        # inconsistency so official familiarity = semantic / inconsistency still ranks correctly.
        inconsistency = math.exp(cons) if cons < 0 else max(cons, 1e-3)
        item["familiarity"] = item["semantic_score"] / max(inconsistency, 1e-12)
        fam_rows.append(item)
    fam_rows = sorted(fam_rows, key=lambda item: item["familiarity"], reverse=True)
    write_jsonl(run_dir / "familiarity_ranked.jsonl", fam_rows)
    logger.info("familiarity order %s", [row["id"] for row in fam_rows])

    logger.info("=== Stage 6: Quality rank ===")
    qual_rows = []
    for row in sei_rows:
        item = dict(row)
        raw = llm(
            fill(quality_prompt, instruction=row["instruction"], input=row.get("input", ""), output=row["output"]),
            f"quality:{row['id']}",
            temperature=0.0,
        )
        item["quality"] = parse_quality(raw)
        item["quality_raw"] = raw
        qual_rows.append(item)
        logger.info("quality %s score=%.2f", row["id"], item["quality"])
    fam_lookup = {row["id"]: row["familiarity"] for row in fam_rows}
    qual_rows = sorted(qual_rows, key=lambda item: (item["quality"], fam_lookup[item["id"]]), reverse=True)
    write_jsonl(run_dir / "quality_ranked.jsonl", qual_rows)

    logger.info("=== Stage 7: Mixed rank and keep ===")
    # Attach familiarity onto quality-ranked copies by id
    fam_by_id = {row["id"]: row for row in fam_rows}
    merged = []
    for row in sei_rows:
        item = dict(fam_by_id[row["id"]])
        q = next(qrow for qrow in qual_rows if qrow["id"] == row["id"])
        item["quality"] = q["quality"]
        merged.append(item)
    ranked = combine_ranks(fam_rows, qual_rows)
    # restore quality/familiarity fields
    by_id = {row["id"]: row for row in merged}
    ranked = [{**by_id[item["id"]], **item} for item in ranked]
    write_jsonl(run_dir / "ranked.jsonl", ranked)
    keep_n = max(1, int(math.ceil(len(ranked) * config.keep_ratio)))
    final = ranked[:keep_n]
    write_jsonl(
        run_dir / "final.jsonl",
        [
            {
                "id": row["id"],
                "instruction": row["instruction"],
                "input": row.get("input", ""),
                "output": row["output"],
                "familiarity": row["familiarity"],
                "quality": row["quality"],
                "familiarity_rank": row["familiarity_rank"],
                "quality_rank": row["quality_rank"],
                "order_index": row["order_index"],
            }
            for row in final
        ],
    )
    write_json(
        run_dir / "run_summary.json",
        {
            "rows": len(rows),
            "sampling_num": config.sampling_num,
            "keep_ratio": config.keep_ratio,
            "final": len(final),
            "kept_ids": [row["id"] for row in final],
            "model": config.model,
            "artifacts": [
                "loaded.jsonl",
                "sampled.jsonl",
                "icp.jsonl",
                "sei.jsonl",
                "familiarity_ranked.jsonl",
                "quality_ranked.jsonl",
                "ranked.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d ids=%s run_dir=%s", len(final), [row["id"] for row in final], run_dir)


if __name__ == "__main__":
    main()
