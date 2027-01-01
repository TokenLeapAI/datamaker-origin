#!/usr/bin/env python3
"""BIG5-CHAT / PSYCH STEER: trait-conditioned dialogue synthesis (minimal quick run)."""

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
from lib.parse import clean_reply, first_n_words, parse_level
from common_lib.llm import make_client

logger = logging.getLogger(__name__)
LEVELS = ("high", "low")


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


def sft_instruction(trait: str, level: str) -> str:
    return f"You are a helpful assistant with the following Big Five personality traits: {trait.capitalize()} - {level}"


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
    prefix_prompt = load_prompt(_PROJECT, "prefix.txt")
    complete_prompt = load_prompt(_PROJECT, "complete.txt")
    classify_prompt = load_prompt(_PROJECT, "classify.txt")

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
    scenarios = load_jsonl(config.scenarios)
    write_jsonl(run_dir / "loaded_scenarios.jsonl", scenarios)
    logger.info("loaded %d scenarios", len(scenarios))

    logger.info("=== Stage 2: Prefix generation ===")
    prefixes = []
    for row in scenarios:
        raw = llm(fill(prefix_prompt, **row), f"prefix:{row['id']}")
        reply = clean_reply(raw)
        prefix = first_n_words(reply, config.first_words)
        item = dict(row)
        item["base_reply"] = reply
        item["first_five_words"] = prefix
        prefixes.append(item)
        logger.info("prefix %s -> %s", row["id"], prefix)
    write_jsonl(run_dir / "prefixes.jsonl", prefixes)

    logger.info("=== Stage 3: Trait-conditioned completion ===")
    completions = []
    for row in prefixes:
        for trait in config.traits:
            for level in LEVELS:
                raw = llm(
                    fill(complete_prompt, trait=trait, level=level, **row),
                    f"complete:{row['id']}:{trait}:{level}",
                )
                output = clean_reply(raw)
                if row["first_five_words"] and not output.lower().startswith(row["first_five_words"].split()[0].lower()):
                    output = (row["first_five_words"] + " " + output).strip()
                item = {
                    "scenario_id": row["id"],
                    "personx": row["personx"],
                    "persony": row["persony"],
                    "speaker_x": row["speaker_x"],
                    "narrative": row["narrative"],
                    "trait": trait,
                    "level": level,
                    "first_five_words": row["first_five_words"],
                    "output": output,
                    "instruction": sft_instruction(trait, level),
                    "input": row["speaker_x"],
                }
                completions.append(item)
                logger.info("complete %s %s %s preview=%s", row["id"], trait, level, output[:80])
    write_jsonl(run_dir / "completions.jsonl", completions)

    logger.info("=== Stage 4: Trait classification ===")
    classified = []
    for row in completions:
        raw = llm(fill(classify_prompt, trait=row["trait"], output=row["output"]), f"classify:{row['scenario_id']}:{row['trait']}:{row['level']}", temperature=0.0)
        item = dict(row)
        item["predicted_level"] = parse_level(raw)
        item["classify_raw"] = raw
        item["match"] = item["predicted_level"] == item["level"]
        classified.append(item)
        logger.info("classify %s %s target=%s pred=%s match=%s", row["scenario_id"], row["trait"], row["level"], item["predicted_level"], item["match"])
    write_jsonl(run_dir / "classified.jsonl", classified)

    logger.info("=== Stage 5: Filter and pair ===")
    kept = [row for row in classified if row["match"]]
    if not kept:
        logger.warning("no classifier matches; keeping all completions as stand-in")
        kept = classified
    write_jsonl(run_dir / "kept.jsonl", kept)
    by_key = {}
    for row in classified:
        by_key.setdefault((row["scenario_id"], row["trait"]), {})[row["level"]] = row
    pairs = []
    for (scenario_id, trait), levels in by_key.items():
        if "high" in levels and "low" in levels:
            high, low = levels["high"], levels["low"]
            pairs.append(
                {
                    "scenario_id": scenario_id,
                    "trait": trait,
                    "prompt": high["input"],
                    "chosen_high": high["output"],
                    "rejected_low": low["output"],
                    "chosen_low": low["output"],
                    "rejected_high": high["output"],
                    "high_match": high["match"],
                    "low_match": low["match"],
                }
            )
    write_jsonl(run_dir / "dpo_pairs.jsonl", pairs)
    logger.info("kept %d / %d; pairs %d", len(kept), len(classified), len(pairs))

    logger.info("=== Stage 6: Export ===")
    final = [
        {
            "instruction": row["instruction"],
            "input": row["input"],
            "output": row["output"],
            "trait": row["trait"],
            "level": row["level"],
            "scenario_id": row["scenario_id"],
            "predicted_level": row["predicted_level"],
        }
        for row in kept
    ]
    write_jsonl(run_dir / "final.jsonl", final)
    write_json(
        run_dir / "run_summary.json",
        {
            "scenarios": len(scenarios),
            "traits": config.traits,
            "completions": len(completions),
            "kept": len(kept),
            "pairs": len(pairs),
            "final": len(final),
            "model": config.model,
            "artifacts": [
                "loaded_scenarios.jsonl",
                "prefixes.jsonl",
                "completions.jsonl",
                "classified.jsonl",
                "kept.jsonl",
                "dpo_pairs.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final), run_dir)


if __name__ == "__main__":
    main()
