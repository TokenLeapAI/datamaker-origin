#!/usr/bin/env python3
"""DataFlow UC2: Condor / seed / filter text SFT synthesis (minimal quick run)."""

from __future__ import annotations

import argparse
import logging
import random
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.condor_tags import CondorTagTree, load_condor_tags  # noqa: E402
from lib.config import bind_text_sft_run_dir, load_text_sft_config  # noqa: E402
from lib.io_utils import (  # noqa: E402
    append_jsonl,
    fill_prompt_template,
    load_corpus_jsonl,
    load_done_ids,
    load_sft_input_jsonl,
    load_text_prompt,
    project_record,
)
from lib.llm_utils import chat, make_client, preview_text  # noqa: E402
from lib.logging_utils import setup_logging  # noqa: E402
from lib.parse import (  # noqa: E402
    parse_alpagasus_score,
    parse_condor_questions,
    parse_improved_answer,
    parse_sft_seed,
)

logger = logging.getLogger(__name__)
_write_lock = threading.Lock()

MINIMUM_SFT_KEYS = ("id", "instruction", "output", "difficulty", "alpagasus_score")
EXTRA_SFT_KEYS = ("model", "generated_at", "topic", "domain", "theme", "task_type", "critique")


def write_record(path: Path, record: dict[str, Any], done: set[str]) -> int:
    record_id = str(record["id"])
    with _write_lock:
        if record_id in done:
            return 0
        append_jsonl(path, record)
        done.add(record_id)
    return 1


def score_alpagasus(
    *,
    client: Any,
    config: Any,
    instruction: str,
    output: str,
    template: str,
    print_llm_io: bool,
) -> float:
    prompt = fill_prompt_template(
        template,
        instruction=instruction,
        input="",
        response=output,
        dimension="quality",
    )
    raw = chat(
        client,
        model=config.model,
        temperature=config.temperature,
        top_p=config.top_p,
        max_tokens=config.max_tokens,
        reasoning=config.reasoning,
        prompt=prompt,
        prompt_name="alpagasus",
        print_llm_io=print_llm_io,
    )
    return parse_alpagasus_score(raw.content)


def refine_answer(
    *,
    client: Any,
    config: Any,
    question: str,
    answer: str,
    critique_template: str,
    refine_template: str,
    print_llm_io: bool,
) -> tuple[str, str]:
    dialogue = [question, answer]
    critique_prompt = fill_prompt_template(critique_template, dialogue=str(dialogue))
    critique_raw = chat(
        client,
        model=config.model,
        temperature=config.temperature,
        top_p=config.top_p,
        max_tokens=config.max_tokens,
        reasoning=config.reasoning,
        prompt=critique_prompt,
        prompt_name="condor_critique",
        print_llm_io=print_llm_io,
    )
    critique = critique_raw.content.strip()
    refine_prompt = fill_prompt_template(
        refine_template,
        question=question,
        answer=answer,
        critique=critique,
    )
    refine_raw = chat(
        client,
        model=config.model,
        temperature=config.temperature,
        top_p=config.top_p,
        max_tokens=config.max_tokens,
        reasoning=config.reasoning,
        prompt=refine_prompt,
        prompt_name="condor_refine",
        print_llm_io=print_llm_io,
    )
    return parse_improved_answer(refine_raw.content), critique


def _resolve_condor_selection(
    tag_tree: CondorTagTree,
    *,
    topic_override: str | None,
    domain_override: str | None,
    theme_override: str | None,
    task_override: str | None,
    use_task_diversity: bool,
    rng: random.Random,
) -> tuple[str, str, str, str | None]:
    topic = topic_override or rng.choice(list(tag_tree.tags.keys()))
    if topic not in tag_tree.tags:
        raise ValueError(f"condor_topic {topic!r} not in condor_tags")

    domain = domain_override or rng.choice(list(tag_tree.tags[topic].keys()))
    if domain not in tag_tree.tags[topic]:
        raise ValueError(
            f"condor_domain {domain!r} not under topic {topic!r} in condor_tags"
        )

    theme = theme_override or rng.choice(tag_tree.tags[topic][domain])
    if theme not in tag_tree.tags[topic][domain]:
        raise ValueError(
            f"condor_theme {theme!r} not under {topic!r}/{domain!r} in condor_tags"
        )

    if task_override is not None:
        if task_override not in tag_tree.task_types:
            raise ValueError(f"condor_task {task_override!r} not in condor_tags task_types")
        task_type = task_override
    elif use_task_diversity:
        task_type = rng.choice(list(tag_tree.task_types))
    else:
        task_type = None
    return topic, domain, theme, task_type


def run_condor(
    *,
    config: Any,
    client: Any,
    templates: dict[str, str],
    print_llm_io: bool,
    include_extra_fields: bool,
    done: set[str],
    rng: random.Random,
) -> tuple[int, int]:
    written = 0
    failures = 0
    num_questions = config.num_samples // 3
    now = datetime.now(timezone.utc).isoformat()
    try:
        tag_tree = load_condor_tags(config.condor_tags)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load condor_tags: %s", exc)
        return 0, 1

    for q_index in range(num_questions):
        try:
            topic, domain, theme, task_type = _resolve_condor_selection(
                tag_tree,
                topic_override=config.condor_topic,
                domain_override=config.condor_domain,
                theme_override=config.condor_theme,
                task_override=config.condor_task,
                use_task_diversity=config.use_task_diversity,
                rng=rng,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("condor selection failed: %s", exc)
            failures += 1
            continue

        prompt = fill_prompt_template(
            templates["condor_question"],
            domain=domain,
            theme=theme,
        )
        if task_type:
            prompt = (
                f"Task Scenario: {task_type}\n\n{prompt}\n\n"
                f'Remember to frame the questions within the context of "{task_type}" scenario.'
            )

        logger.info(
            "[%d/%d] topic=%s domain=%s theme=%s task=%s",
            q_index + 1,
            num_questions,
            topic,
            domain,
            theme,
            task_type,
        )
        try:
            raw = chat(
                client,
                model=config.model,
                temperature=config.temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                prompt=prompt,
                prompt_name="condor_question",
                print_llm_io=print_llm_io,
            )
            questions = parse_condor_questions(raw.content)
        except Exception as exc:  # noqa: BLE001
            logger.error("condor question batch %d failed: %s", q_index, exc)
            failures += 1
            continue

        for difficulty, question in questions.items():
            record_id = f"condor_{q_index}_{difficulty.lower()}"
            if record_id in done:
                logger.info("skip existing id=%s", record_id)
                continue
            try:
                answer_prompt = fill_prompt_template(
                    templates["condor_answer"], question=question
                )
                answer_raw = chat(
                    client,
                    model=config.model,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    max_tokens=config.max_tokens,
                    reasoning=config.reasoning,
                    prompt=answer_prompt,
                    prompt_name="condor_answer",
                    print_llm_io=print_llm_io,
                )
                answer = answer_raw.content.strip()
                if not answer:
                    raise ValueError("empty answer")
                refined, critique = refine_answer(
                    client=client,
                    config=config,
                    question=question,
                    answer=answer,
                    critique_template=templates["condor_critique"],
                    refine_template=templates["condor_refine"],
                    print_llm_io=print_llm_io,
                )
                score = None
                if config.apply_alpagasus:
                    score = score_alpagasus(
                        client=client,
                        config=config,
                        instruction=question,
                        output=refined,
                        template=templates["alpagasus"],
                        print_llm_io=print_llm_io,
                    )
                    if not (
                        config.alpagasus_min_score
                        <= score
                        <= config.alpagasus_max_score
                    ):
                        logger.info(
                            "drop id=%s alpagasus_score=%.2f outside [%.1f, %.1f]",
                            record_id,
                            score,
                            config.alpagasus_min_score,
                            config.alpagasus_max_score,
                        )
                        continue
            except Exception as exc:  # noqa: BLE001
                logger.error("condor item %s failed: %s", record_id, exc)
                failures += 1
                continue

            record = {
                "id": record_id,
                "instruction": question,
                "output": refined,
                "difficulty": difficulty,
                "alpagasus_score": score,
                "topic": topic,
                "domain": domain,
                "theme": theme,
                "task_type": task_type,
                "critique": critique,
                "model": config.model,
                "generated_at": now,
            }
            projected = project_record(
                record, MINIMUM_SFT_KEYS, EXTRA_SFT_KEYS, include_extra=include_extra_fields
            )
            wrote = write_record(config.output_files["sft"], projected, done)
            written += wrote
            logger.info("wrote id=%s difficulty=%s score=%s", record_id, difficulty, score)

    return written, failures


def run_seed(
    *,
    config: Any,
    client: Any,
    templates: dict[str, str],
    print_llm_io: bool,
    include_extra_fields: bool,
    done: set[str],
) -> tuple[int, int]:
    written = 0
    failures = 0
    now = datetime.now(timezone.utc).isoformat()
    try:
        corpus = load_corpus_jsonl(config.corpus)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load corpus: %s", exc)
        return 0, 1

    for index, item in enumerate(corpus, start=1):
        record_id = f"seed_{item['id']}"
        if record_id in done:
            logger.info("skip existing id=%s", record_id)
            continue
        logger.info(
            "[%d/%d] corpus=%s preview=%r",
            index,
            len(corpus),
            item["id"],
            preview_text(item["raw_content"]),
        )
        try:
            prompt = fill_prompt_template(
                templates["sft_seed"], content=item["raw_content"]
            )
            raw = chat(
                client,
                model=config.model,
                temperature=config.temperature,
                top_p=config.top_p,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                prompt=prompt,
                prompt_name="sft_seed",
                print_llm_io=print_llm_io,
            )
            parsed = parse_sft_seed(raw.content)
            score = None
            if config.apply_alpagasus:
                score = score_alpagasus(
                    client=client,
                    config=config,
                    instruction=parsed["instruction"],
                    output=parsed["output"],
                    template=templates["alpagasus"],
                    print_llm_io=print_llm_io,
                )
                if not (
                    config.alpagasus_min_score <= score <= config.alpagasus_max_score
                ):
                    logger.info("drop id=%s alpagasus_score=%.2f", record_id, score)
                    continue
        except Exception as exc:  # noqa: BLE001
            logger.error("seed item %s failed: %s", record_id, exc)
            failures += 1
            continue

        record = {
            "id": record_id,
            "instruction": parsed["instruction"],
            "output": parsed["output"],
            "difficulty": None,
            "alpagasus_score": score,
            "model": config.model,
            "generated_at": now,
        }
        projected = project_record(
            record, MINIMUM_SFT_KEYS, EXTRA_SFT_KEYS, include_extra=include_extra_fields
        )
        wrote = write_record(config.output_files["sft"], projected, done)
        written += wrote
        logger.info("wrote id=%s", record_id)
    return written, failures


def run_filter(
    *,
    config: Any,
    client: Any,
    templates: dict[str, str],
    print_llm_io: bool,
    include_extra_fields: bool,
    done: set[str],
) -> tuple[int, int]:
    written = 0
    failures = 0
    now = datetime.now(timezone.utc).isoformat()
    try:
        items = load_sft_input_jsonl(config.sft_input)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load sft_input: %s", exc)
        return 0, 1

    for index, item in enumerate(items, start=1):
        record_id = f"filter_{item['id']}"
        if record_id in done:
            logger.info("skip existing id=%s", record_id)
            continue
        instruction = item["instruction"]
        output = item["output"]
        if len(instruction) < config.min_instruction_chars or len(output) < config.min_output_chars:
            logger.info("drop id=%s rule-filter too short", record_id)
            continue
        logger.info("[%d/%d] filter id=%s", index, len(items), item["id"])
        try:
            score = None
            if config.apply_alpagasus:
                score = score_alpagasus(
                    client=client,
                    config=config,
                    instruction=instruction,
                    output=output,
                    template=templates["alpagasus"],
                    print_llm_io=print_llm_io,
                )
                if not (
                    config.alpagasus_min_score <= score <= config.alpagasus_max_score
                ):
                    logger.info("drop id=%s alpagasus_score=%.2f", record_id, score)
                    continue
        except Exception as exc:  # noqa: BLE001
            logger.error("filter item %s failed: %s", record_id, exc)
            failures += 1
            continue

        record = {
            "id": record_id,
            "instruction": instruction,
            "output": output,
            "difficulty": item.get("difficulty"),
            "alpagasus_score": score,
            "model": config.model,
            "generated_at": now,
        }
        projected = project_record(
            record, MINIMUM_SFT_KEYS, EXTRA_SFT_KEYS, include_extra=include_extra_fields
        )
        wrote = write_record(config.output_files["sft"], projected, done)
        written += wrote
        logger.info("wrote id=%s", record_id)
    return written, failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DataFlow text SFT pipeline (minimal quick run)"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_PROJECT_DIR / "io_data/config/text_sft_quick.yaml",
    )
    parser.add_argument("--include-extra-fields", action="store_true")
    parser.add_argument("--print-llm-io", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = bind_text_sft_run_dir(load_text_sft_config(args.config.resolve()))
    except Exception as exc:  # noqa: BLE001
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    setup_logging(config.run_log)
    seed = config.random_seed if config.random_seed is not None else random.randrange(2**31)
    rng = random.Random(seed)
    logger.info(
        "run_dir=%s mode=%s model=%s seed=%d",
        config.output_dir,
        config.mode,
        config.model,
        seed,
    )

    templates = {
        "condor_question": load_text_prompt(config.prompt_condor_question_path),
        "condor_answer": load_text_prompt(config.prompt_condor_answer_path),
        "condor_critique": load_text_prompt(config.prompt_condor_critique_path),
        "condor_refine": load_text_prompt(config.prompt_condor_refine_path),
        "alpagasus": load_text_prompt(config.prompt_alpagasus_path),
        "sft_seed": load_text_prompt(config.prompt_sft_seed_path),
    }
    client = make_client()
    done = (
        load_done_ids(config.output_files["sft"])
        if config.output_files["sft"].exists()
        else set()
    )
    if done:
        logger.info("resume existing sft records=%d", len(done))

    if config.mode == "condor":
        written, failures = run_condor(
            config=config,
            client=client,
            templates=templates,
            print_llm_io=args.print_llm_io,
            include_extra_fields=args.include_extra_fields,
            done=done,
            rng=rng,
        )
    elif config.mode == "seed":
        written, failures = run_seed(
            config=config,
            client=client,
            templates=templates,
            print_llm_io=args.print_llm_io,
            include_extra_fields=args.include_extra_fields,
            done=done,
        )
    else:
        written, failures = run_filter(
            config=config,
            client=client,
            templates=templates,
            print_llm_io=args.print_llm_io,
            include_extra_fields=args.include_extra_fields,
            done=done,
        )

    logger.info(
        "done written=%d failures=%d run_dir=%s",
        written,
        failures,
        config.output_dir,
    )
    if written == 0 and not done:
        return 1
    if failures > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
