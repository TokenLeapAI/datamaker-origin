#!/usr/bin/env python3
"""ExTrActor: AirQA instruction data synthesis (minimal quick run)."""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

from lib.actor import collect_trajectory, sliding_window_sharegpt
from lib.config import ExtractorConfig, bind_run_output_dir, load_config
from lib.env import PaperEnv
from lib.explorer import try_explore
from lib.io_utils import (
    append_jsonl,
    load_done_example_ids,
    load_json,
    load_jsonl,
    load_text_prompt,
)
from lib.parse import ParseError
from lib.tracker import (
    build_evaluators_prompt,
    merge_multiple,
    track_retrieval,
    track_single,
)

logger = logging.getLogger(__name__)

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
FILE_LOG_LEVEL = "DEBUG"
DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_REASONING_EFFORTS = frozenset({"low", "medium", "high", "minimal", "none"})

MINIMUM_EXAMPLE_KEYS = (
    "uuid",
    "question",
    "answer_format",
    "tags",
    "anchor_pdf",
    "reference_pdf",
    "conference",
    "evaluator",
    "annotator",
    "context",
    "answer",
)
EXTRA_EXAMPLE_KEYS = ("mode", "explore_func", "from", "model", "generated_at")


def setup_logging(config: ExtractorConfig) -> Path:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    file_log_path = config.run_log
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, LOG_LEVEL.upper()))
    console_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root.addHandler(console_handler)

    # mode="a": mode="w" truncates on Python 3.9 when httpx logs after logging.shutdown()
    file_handler = logging.FileHandler(file_log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(getattr(logging, FILE_LOG_LEVEL.upper()))
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root.addHandler(file_handler)
    return file_log_path


def _resolve_api_key() -> str:
    value = os.environ.get("OPENAI_API_KEY", "").strip()
    if value:
        return value
    raise RuntimeError("Set OPENAI_API_KEY before running.")


def _resolve_base_url() -> str:
    value = os.environ.get("OPENAI_BASE_URL", "").strip()
    return value or DEFAULT_OPENAI_BASE_URL


def _uses_openrouter_reasoning(base_url: str | None) -> bool:
    if not base_url:
        return False
    return "openrouter.ai" in base_url.lower()


def make_client() -> OpenAI:
    return OpenAI(api_key=_resolve_api_key(), base_url=_resolve_base_url())


def normalize_openrouter_reasoning(
    reasoning: Any,
) -> dict[str, Any] | None:
    """Normalize YAML reasoning values to OpenRouter's reasoning object."""
    if reasoning is None:
        return None
    if isinstance(reasoning, bool):
        return {"enabled": True} if reasoning else {"effort": "none"}
    if isinstance(reasoning, int):
        if reasoning < 0:
            raise ValueError("reasoning max_tokens must be non-negative")
        return {"max_tokens": reasoning}
    if isinstance(reasoning, str):
        return {"effort": reasoning}
    if isinstance(reasoning, dict):
        return reasoning
    raise TypeError(
        "reasoning must be bool, effort str, max_tokens int, dict, or null, "
        f"got {type(reasoning).__name__}"
    )


def normalize_openai_reasoning_effort(reasoning: Any) -> str | None:
    """Map YAML reasoning values onto OpenAI's reasoning_effort when possible."""
    if reasoning is None:
        return None
    if isinstance(reasoning, bool):
        return None if reasoning else "none"
    if isinstance(reasoning, int):
        logger.warning(
            "Ignoring integer reasoning budget (%s); OpenAI uses reasoning_effort, "
            "not max_tokens. Prefer an effort string or use OpenRouter.",
            reasoning,
        )
        return None
    if isinstance(reasoning, str):
        if reasoning in OPENAI_REASONING_EFFORTS:
            return reasoning
        logger.warning(
            "Ignoring unsupported OpenAI reasoning_effort %r; "
            "supported: %s",
            reasoning,
            ", ".join(sorted(OPENAI_REASONING_EFFORTS)),
        )
        return None
    if isinstance(reasoning, dict):
        effort = reasoning.get("effort")
        if isinstance(effort, str) and effort in OPENAI_REASONING_EFFORTS:
            return effort
        if "max_tokens" in reasoning:
            logger.warning(
                "Ignoring reasoning.max_tokens on OpenAI-compatible endpoint; "
                "use effort or switch to OpenRouter."
            )
        return None
    raise TypeError(
        "reasoning must be bool, effort str, max_tokens int, dict, or null, "
        f"got {type(reasoning).__name__}"
    )


def log_llm_io(kind: str, prompt_name: str, text: str, *, enabled: bool) -> None:
    if not enabled:
        return
    stage = prompt_name.upper()
    logger.info("=== %s %s BEGIN ===\n%s\n=== %s %s END ===", stage, kind, text, stage, kind)


def project_record(
    record: dict,
    keys: tuple[str, ...],
    extra: tuple[str, ...],
    *,
    include_extra: bool,
) -> dict:
    projected = {key: record[key] for key in keys if key in record}
    if include_extra:
        for key in extra:
            if key in record:
                projected[key] = record[key]
    return projected


def chat(
    client: OpenAI,
    *,
    prompt: str,
    model: str,
    temperature: float,
    max_tokens: int,
    reasoning: Any,
    prompt_name: str,
    print_llm_io: bool,
    system: str | None = None,
) -> str:
    if system:
        log_llm_io("SYSTEM", prompt_name, system, enabled=print_llm_io)
    log_llm_io("PROMPT", prompt_name, prompt, enabled=print_llm_io)
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    base_url = str(getattr(client, "base_url", "") or "")
    if _uses_openrouter_reasoning(base_url):
        reasoning_payload = normalize_openrouter_reasoning(reasoning)
        if reasoning_payload is not None:
            kwargs["extra_body"] = {"reasoning": reasoning_payload}
    else:
        effort = normalize_openai_reasoning_effort(reasoning)
        if effort is not None:
            kwargs["reasoning_effort"] = effort

    response = client.chat.completions.create(**kwargs)
    text = ""
    if response.choices:
        message = response.choices[0].message
        text = (message.content if message is not None else None) or ""
    log_llm_io("RESPONSE", prompt_name, text, enabled=print_llm_io)
    return text


def make_chat_fn(
    client: OpenAI,
    config: ExtractorConfig,
    *,
    print_llm_io: bool,
) -> Callable[..., str]:
    def chat_fn(*, prompt: str, prompt_name: str, system: str | None = None) -> str:
        return chat(
            client,
            prompt=prompt,
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            prompt_name=prompt_name,
            print_llm_io=print_llm_io,
            system=system,
        )

    return chat_fn


def synthesize_example(
    *,
    mode: str,
    papers: list[dict[str, Any]],
    papers_by_id: dict[str, dict[str, Any]],
    config: ExtractorConfig,
    chat_fn: Callable[..., str],
    single_template: str,
    retrieval_template: str,
    tracker_template: str,
    evaluators_prompt: str,
    rng: random.Random,
    single_pool: list[dict[str, Any]],
) -> dict[str, Any] | None:
    if mode == "multiple":
        if len(single_pool) < 2:
            logger.warning("Need >=2 single examples before multiple merge; skipping")
            return None
        a, b = rng.sample(single_pool, 2)
        example = merge_multiple(
            a, b, papers_by_id=papers_by_id, model_name=config.model
        )
        logger.info(
            "Multiple merge from %s + %s -> %s",
            a["uuid"],
            b["uuid"],
            example["uuid"],
        )
        return example

    explored = try_explore(
        papers,
        mode=mode,
        explore_func=config.explore_func,
        single_template=single_template,
        retrieval_template=retrieval_template,
        chat_fn=chat_fn,
        rng=rng,
        attempts=config.explore_attempts,
    )
    logger.info(
        "Explorer mode=%s func=%s paper=%s q_preview=%s",
        mode,
        explored.get("explore_func"),
        explored.get("anchor_pdf"),
        (explored.get("question") or "")[:80],
    )

    if mode == "retrieval":
        return track_retrieval(explored, model_name=config.model)

    try:
        return track_single(
            explored,
            evaluators_prompt=evaluators_prompt,
            template=tracker_template,
            chat_fn=chat_fn,
            model_name=config.model,
        )
    except ParseError as exc:
        logger.warning("Tracker failed: %s", exc)
        return None


def run_pipeline(
    config: ExtractorConfig,
    *,
    print_llm_io: bool,
    include_extra_fields: bool,
) -> None:
    log_path = setup_logging(config)
    logger.info("Run output dir: %s", config.output_dir)
    logger.info("Log file: %s", log_path)

    papers = load_jsonl(config.papers)
    evaluations = load_json(config.evaluations)
    if not isinstance(evaluations, dict) or not evaluations:
        raise ValueError("evaluations.json must be a non-empty object")
    papers_by_id = {str(p["uuid"]): p for p in papers}
    logger.info("Loaded %d papers; %d evaluation functions", len(papers), len(evaluations))

    seed = config.random_seed if config.random_seed is not None else random.randrange(1 << 30)
    rng = random.Random(seed)
    logger.info("random_seed=%s", seed)

    client = make_client()
    chat_fn = make_chat_fn(client, config, print_llm_io=print_llm_io)
    single_template = load_text_prompt(config.prompt_explorer_single_path)
    retrieval_template = load_text_prompt(config.prompt_explorer_retrieval_path)
    tracker_template = load_text_prompt(config.prompt_tracker_single_path)
    actor_template = load_text_prompt(config.prompt_actor_react_path)
    evaluators_prompt = build_evaluators_prompt(evaluations)
    env = PaperEnv(papers, retrieve_limit=config.retrieve_limit)

    done = load_done_example_ids(config.examples_output)
    single_pool: list[dict[str, Any]] = []
    n_examples = 0
    n_sharegpt = 0
    mode_cycle = list(config.modes)

    attempt = 0
    max_attempts = config.n_examples * 4
    while n_examples < config.n_examples and attempt < max_attempts:
        attempt += 1
        mode = mode_cycle[n_examples % len(mode_cycle)]
        # Prefer producing a single before multiple if both requested
        if mode == "multiple" and len(single_pool) < 2:
            mode = "single"
        logger.info(
            "=== Stage example %d/%d attempt=%d mode=%s ===",
            n_examples + 1,
            config.n_examples,
            attempt,
            mode,
        )
        try:
            example = synthesize_example(
                mode=mode,
                papers=papers,
                papers_by_id=papers_by_id,
                config=config,
                chat_fn=chat_fn,
                single_template=single_template,
                retrieval_template=retrieval_template,
                tracker_template=tracker_template,
                evaluators_prompt=evaluators_prompt,
                rng=rng,
                single_pool=single_pool,
            )
        except Exception as exc:  # noqa: BLE001 - stage isolation for quick run
            logger.warning("Example synthesis failed: %s", exc)
            continue
        if example is None:
            continue
        if example["uuid"] in done:
            continue

        example["model"] = config.model
        example["generated_at"] = datetime.now(timezone.utc).isoformat()
        out_example = project_record(
            example,
            MINIMUM_EXAMPLE_KEYS,
            EXTRA_EXAMPLE_KEYS,
            include_extra=include_extra_fields,
        )
        append_jsonl(config.examples_output, out_example)
        done.add(example["uuid"])
        if "single" in (example.get("tags") or []):
            single_pool.append(example)
        n_examples += 1
        logger.info(
            "Wrote example uuid=%s tags=%s",
            example["uuid"],
            example.get("tags"),
        )

        logger.info("=== Actor trajectory for %s ===", example["uuid"])
        try:
            trajectory = collect_trajectory(
                example,
                env=env,
                template=actor_template,
                chat_fn=chat_fn,
                max_turns=config.max_turns,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Actor failed for %s: %s", example["uuid"], exc)
            continue
        logger.info(
            "Trajectory turns=%d ended_with_answer=%s",
            len(trajectory["turns"]),
            trajectory["ended_with_answer"],
        )
        windows = sliding_window_sharegpt(
            trajectory,
            window_size=config.window_size,
            model=config.model,
            drop_invalid_ending=True,
        )
        logger.info(
            "ShareGPT windows kept=%d (invalid endings dropped)",
            len(windows),
        )
        for record in windows:
            append_jsonl(config.sharegpt_output, record)
            n_sharegpt += 1

    logger.info(
        "Done. examples=%d sharegpt_records=%d output_dir=%s",
        n_examples,
        n_sharegpt,
        config.output_dir,
    )
    if n_examples == 0:
        raise SystemExit("No examples produced; see run.log")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ExTrActor instruction data synthesis (minimal quick run)"
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML config (e.g. io_data/config/quick.yaml)",
    )
    parser.add_argument(
        "--include-extra-fields",
        action="store_true",
        help="Include provenance fields in examples.jsonl",
    )
    parser.add_argument(
        "--print-llm-io",
        action="store_true",
        help="Print full LLM prompts and responses to stdout and the run log",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = bind_run_output_dir(load_config(args.config.resolve()))
    run_pipeline(
        config,
        print_llm_io=args.print_llm_io,
        include_extra_fields=args.include_extra_fields,
    )


if __name__ == "__main__":
    main()
