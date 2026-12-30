#!/usr/bin/env python3
"""PUGC: quality-filter UGC, generate reader instructions, and build preference pairs."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.io_utils import fill, load_jsonl, load_prompt, write_json, write_jsonl
from lib.parse import choose_pair, parse_bool, parse_quality, parse_reward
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
    client = make_client()
    example = config.example.read_text(encoding="utf-8").strip()
    prompts = {name: load_prompt(_PROJECT, name) for name in ("quality.txt", "instruction.txt", "filter.txt", "policy.txt", "reward.txt")}

    logger.info("=== Stage 1: Load ===")
    docs = load_jsonl(config.ugc)
    write_jsonl(run_dir / "loaded_ugc.jsonl", docs)
    logger.info("loaded %d UGC docs", len(docs))

    logger.info("=== Stage 2: Quality scoring ===")
    quality_rows, kept = [], []
    for row in docs:
        raw = chat(
            client,
            fill(prompts["quality.txt"], ugc=row["text"]),
            config.model,
            config.quality_temperature,
            256,
            config.reasoning,
            args.print_llm_io,
            f"quality:{row['id']}",
        )
        score = parse_quality(raw)
        item = dict(row)
        item["quality_raw"] = raw
        item["quality_score"] = score
        quality_rows.append(item)
        if score is not None and score >= config.quality_keep_min:
            kept.append(item)
            logger.info("keep %s score=%s", row["id"], score)
        else:
            logger.info("drop %s score=%s", row["id"], score)
    write_jsonl(run_dir / "quality.jsonl", quality_rows)
    write_jsonl(run_dir / "quality_kept.jsonl", kept)

    logger.info("=== Stage 3: Instruction generation ===")
    instructions = []
    for row in kept:
        raw = chat(
            client,
            fill(prompts["instruction.txt"], example=example, ugc=row["text"]),
            config.model,
            config.instruction_temperature,
            256,
            config.reasoning,
            args.print_llm_io,
            f"instruction:{row['id']}",
        )
        item = dict(row)
        item["instruction"] = raw.strip()
        instructions.append(item)
        logger.info("instruction %s: %s", row["id"], item["instruction"][:120])
    write_jsonl(run_dir / "instructions.jsonl", instructions)

    logger.info("=== Stage 4: Relevance filter ===")
    decisions, filtered = [], []
    for row in instructions:
        raw = chat(
            client,
            fill(prompts["filter.txt"], ugc=row["text"], instruction=row["instruction"]),
            config.model,
            0.0,
            8,
            config.reasoning,
            args.print_llm_io,
            f"filter:{row['id']}",
        )
        flag = parse_bool(raw)
        decisions.append({"id": row["id"], "raw": raw, "keep": flag is True})
        if flag is True:
            filtered.append(row)
            logger.info("keep relevant %s", row["id"])
        else:
            logger.info("drop irrelevant %s raw=%s", row["id"], raw.strip())
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)
    write_jsonl(run_dir / "filtered.jsonl", filtered)

    logger.info("=== Stage 5: Response sampling ===")
    responses = []
    for row in filtered:
        for i in range(config.n_responses):
            raw = chat(
                client,
                fill(prompts["policy.txt"], instruction=row["instruction"]),
                config.model,
                config.policy_temperature,
                config.max_tokens,
                config.reasoning,
                args.print_llm_io,
                f"policy:{row['id']}:{i}",
            )
            responses.append(
                {
                    "id": f"{row['id']}-r{i}",
                    "ugc_id": row["id"],
                    "instruction": row["instruction"],
                    "ugc": row["text"],
                    "text": raw.strip(),
                }
            )
    write_jsonl(run_dir / "responses.jsonl", responses)
    logger.info("sampled %d responses", len(responses))

    logger.info("=== Stage 6: Reference reward scoring ===")
    rewards = []
    for row in responses:
        samples = []
        for i in range(config.n_reward):
            raw = chat(
                client,
                fill(prompts["reward.txt"], instruction=row["instruction"], response=row["text"], ugc=row["ugc"]),
                config.model,
                config.reward_temperature,
                384,
                config.reasoning,
                args.print_llm_io,
                f"reward:{row['id']}:{i}",
            )
            score = parse_reward(raw)
            samples.append({"raw": raw, "score": score})
        valid = [item["score"] for item in samples if item["score"] is not None]
        mean = sum(valid) / len(valid) if valid else 0.0
        item = dict(row)
        item["reward_samples"] = samples
        item["score"] = mean
        rewards.append(item)
        logger.info("reward %s mean=%.2f", row["id"], mean)
    write_jsonl(run_dir / "rewards.jsonl", rewards)

    logger.info("=== Stage 7: Pair construction ===")
    by_ugc: dict[str, list[dict]] = {}
    for row in rewards:
        by_ugc.setdefault(row["ugc_id"], []).append(row)
    final = []
    for ugc_id, items in by_ugc.items():
        pair = choose_pair(items)
        if pair is None:
            logger.info("skip pair %s because scores tied or incomplete", ugc_id)
            continue
        chosen, rejected = pair
        final.append(
            {
                "id": ugc_id,
                "instruction": chosen["instruction"],
                "chosen": chosen["text"],
                "rejected": rejected["text"],
                "chosen_score": chosen["score"],
                "rejected_score": rejected["score"],
                "ugc": chosen["ugc"],
                "reference": chosen["ugc"],
            }
        )
        logger.info("pair %s chosen=%.2f rejected=%.2f", ugc_id, chosen["score"], rejected["score"])
    write_jsonl(run_dir / "final.jsonl", final)
    write_json(
        run_dir / "run_summary.json",
        {
            "loaded": len(docs),
            "quality_kept": len(kept),
            "filtered": len(filtered),
            "responses": len(responses),
            "final": len(final),
            "model": config.model,
            "artifacts": [
                "loaded_ugc.jsonl",
                "quality.jsonl",
                "quality_kept.jsonl",
                "instructions.jsonl",
                "filter_decisions.jsonl",
                "filtered.jsonl",
                "responses.jsonl",
                "rewards.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final), run_dir)


if __name__ == "__main__":
    main()
