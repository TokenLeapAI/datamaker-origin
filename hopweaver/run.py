#!/usr/bin/env python3
"""Synthesize HopWeaver bridge and comparison multi-hop questions (minimal quick run)."""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import threading
from pathlib import Path
from typing import Any

from openai import OpenAI

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.bridge import project_bridge_record, synthesize_one_bridge  # noqa: E402
from lib.comparison import (  # noqa: E402
    project_comparison_record,
    synthesize_one_comparison,
)
from lib.config import HopWeaverConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.io_utils import (  # noqa: E402
    append_jsonl,
    load_corpus_jsonl,
    load_done_keys,
    load_text_prompt,
)
from lib.retrieve import build_corpus_index  # noqa: E402

logger = logging.getLogger(__name__)
_log_lock = threading.Lock()
_write_lock = threading.Lock()

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
FILE_LOG_LEVEL = "DEBUG"
DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_REASONING_EFFORTS = frozenset({"low", "medium", "high", "minimal", "none"})


def setup_logging(config: HopWeaverConfig) -> Path:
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


def chat(
    client: OpenAI,
    *,
    config: HopWeaverConfig,
    prompt: str,
    prompt_name: str,
    print_llm_io: bool,
) -> str:
    log_llm_io("PROMPT", prompt_name, prompt, enabled=print_llm_io)
    kwargs: dict[str, Any] = {
        "model": config.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "top_p": config.top_p,
    }
    base_url = str(getattr(client, "base_url", "") or "")
    if _uses_openrouter_reasoning(base_url):
        reasoning_payload = normalize_openrouter_reasoning(config.reasoning)
        if reasoning_payload is not None:
            kwargs["extra_body"] = {"reasoning": reasoning_payload}
    else:
        effort = normalize_openai_reasoning_effort(config.reasoning)
        if effort is not None:
            kwargs["reasoning_effort"] = effort

    response = client.chat.completions.create(**kwargs)
    text = ""
    if response.choices:
        message = response.choices[0].message
        text = (message.content if message is not None else None) or ""
    log_llm_io("RESPONSE", prompt_name, text, enabled=print_llm_io)
    return text


def load_templates(config: HopWeaverConfig) -> dict[str, str]:
    return {
        "entity_extraction": load_text_prompt(config.prompt_entity_extraction_path),
        "sub_question": load_text_prompt(config.prompt_sub_question_path),
        "multi_hop_synthesis": load_text_prompt(config.prompt_multi_hop_synthesis_path),
        "bridge_polisher": load_text_prompt(config.prompt_bridge_polisher_path),
        "compare_entity_extraction": load_text_prompt(
            config.prompt_compare_entity_extraction_path
        ),
        "compare_entity_filter": load_text_prompt(config.prompt_compare_entity_filter_path),
        "compare_query_generator": load_text_prompt(
            config.prompt_compare_query_generator_path
        ),
        "compare_question_builder": load_text_prompt(
            config.prompt_compare_question_builder_path
        ),
        "comparison_polisher": load_text_prompt(config.prompt_comparison_polisher_path),
    }


def run_bridge_stage(
    *,
    documents: list[dict],
    index,
    config: HopWeaverConfig,
    templates: dict[str, str],
    client: OpenAI,
    rng: random.Random,
    include_extra_fields: bool,
    print_llm_io: bool,
) -> tuple[int, int]:
    logger.info("=== Stage: bridge synthesis (target=%d) ===", config.bridge_count)
    if config.bridge_count <= 0:
        logger.info("bridge_count=0; skipping")
        return 0, 0

    done = load_done_keys(config.bridge_output, question_type="bridge")
    logger.info("Existing bridge keys: %d", len(done))
    successes = 0
    failures = 0
    used_source_ids: set[str] = set()
    max_attempts = config.bridge_count * config.max_attempts_multiplier
    attempt = 0

    def chat_fn(*, prompt: str, prompt_name: str, print_llm_io: bool) -> str:
        return chat(
            client,
            config=config,
            prompt=prompt,
            prompt_name=prompt_name,
            print_llm_io=print_llm_io,
        )

    while successes < config.bridge_count and attempt < max_attempts:
        attempt += 1
        logger.info(
            "Bridge attempt %d/%d (have %d/%d)",
            attempt,
            max_attempts,
            successes,
            config.bridge_count,
        )
        try:
            record = synthesize_one_bridge(
                documents=documents,
                index=index,
                config=config,
                templates=templates,
                chat=chat_fn,
                rng=rng,
                print_llm_io=print_llm_io,
                used_source_ids=used_source_ids,
            )
        except Exception as exc:  # noqa: BLE001
            failures += 1
            logger.exception("Bridge attempt failed: %s", exc)
            continue
        if record is None:
            failures += 1
            continue
        key = record["resume_key"]
        with _write_lock:
            if key in done:
                logger.info("Skip existing bridge key=%s", key)
                continue
            projected = project_bridge_record(
                record, include_extra_fields=include_extra_fields
            )
            append_jsonl(config.bridge_output, projected)
            done.add(key)
        successes += 1
        logger.info("Wrote bridge question key=%s status=%s", key, record["polish_status"])

    logger.info("Bridge stage done: successes=%d failures=%d", successes, failures)
    return successes, failures


def run_comparison_stage(
    *,
    documents: list[dict],
    index,
    config: HopWeaverConfig,
    templates: dict[str, str],
    client: OpenAI,
    rng: random.Random,
    include_extra_fields: bool,
    print_llm_io: bool,
) -> tuple[int, int]:
    logger.info(
        "=== Stage: comparison synthesis (target=%d) ===", config.comparison_count
    )
    if config.comparison_count <= 0:
        logger.info("comparison_count=0; skipping")
        return 0, 0

    done = load_done_keys(config.comparison_output, question_type="comparison")
    logger.info("Existing comparison keys: %d", len(done))
    successes = 0
    failures = 0
    used_source_ids: set[str] = set()
    max_attempts = config.comparison_count * config.max_attempts_multiplier
    attempt = 0

    def chat_fn(*, prompt: str, prompt_name: str, print_llm_io: bool) -> str:
        return chat(
            client,
            config=config,
            prompt=prompt,
            prompt_name=prompt_name,
            print_llm_io=print_llm_io,
        )

    while successes < config.comparison_count and attempt < max_attempts:
        attempt += 1
        logger.info(
            "Comparison attempt %d/%d (have %d/%d)",
            attempt,
            max_attempts,
            successes,
            config.comparison_count,
        )
        try:
            record = synthesize_one_comparison(
                documents=documents,
                index=index,
                config=config,
                templates=templates,
                chat=chat_fn,
                rng=rng,
                print_llm_io=print_llm_io,
                used_source_ids=used_source_ids,
            )
        except Exception as exc:  # noqa: BLE001
            failures += 1
            logger.exception("Comparison attempt failed: %s", exc)
            continue
        if record is None:
            failures += 1
            continue
        key = record["resume_key"]
        with _write_lock:
            if key in done:
                logger.info("Skip existing comparison key=%s", key)
                continue
            projected = project_comparison_record(
                record, include_extra_fields=include_extra_fields
            )
            append_jsonl(config.comparison_output, projected)
            done.add(key)
        successes += 1
        logger.info(
            "Wrote comparison question key=%s status=%s",
            key,
            record["polish_status"],
        )

    logger.info("Comparison stage done: successes=%d failures=%d", successes, failures)
    return successes, failures


def run_pipeline(
    config: HopWeaverConfig,
    *,
    include_extra_fields: bool,
    print_llm_io: bool,
) -> int:
    config = bind_run_output_dir(config)
    file_log_path = setup_logging(config)
    logger.info("Output dir: %s", config.output_dir)
    logger.info("Run log file: %s", file_log_path)
    logger.info("Loading corpus from %s", config.corpus)

    documents = load_corpus_jsonl(config.corpus)
    logger.info(
        "Loaded %d documents (backend=%s)",
        len(documents),
        config.retrieval_backend,
    )
    preview_n = min(5, len(documents))
    for i, doc in enumerate(documents[:preview_n], start=1):
        logger.info(
            "preview [%d/%d] id=%s title=%s",
            i,
            len(documents),
            doc["id"],
            doc["title"],
        )
    if len(documents) > preview_n:
        logger.info("... %d more documents omitted from log", len(documents) - preview_n)

    index = build_corpus_index(documents, config)
    templates = load_templates(config)
    client = make_client()

    if config.random_seed is None:
        resolved_seed = random.SystemRandom().randint(0, 2**31 - 1)
        logger.info("RNG seed (auto-generated): %d", resolved_seed)
    else:
        resolved_seed = config.random_seed
        logger.info("RNG seed: %d", resolved_seed)
    rng = random.Random(resolved_seed)

    bridge_ok, bridge_fail = run_bridge_stage(
        documents=documents,
        index=index,
        config=config,
        templates=templates,
        client=client,
        rng=rng,
        include_extra_fields=include_extra_fields,
        print_llm_io=print_llm_io,
    )
    compare_ok, compare_fail = run_comparison_stage(
        documents=documents,
        index=index,
        config=config,
        templates=templates,
        client=client,
        rng=rng,
        include_extra_fields=include_extra_fields,
        print_llm_io=print_llm_io,
    )

    logger.info("=== Stage: complete ===")
    logger.info(
        "bridge successes=%d failures=%d | comparison successes=%d failures=%d",
        bridge_ok,
        bridge_fail,
        compare_ok,
        compare_fail,
    )
    logger.info("bridge_output=%s", config.bridge_output)
    logger.info("comparison_output=%s", config.comparison_output)

    target_bridge = config.bridge_count
    target_compare = config.comparison_count
    if target_bridge > 0 and bridge_ok == 0 and bridge_fail > 0:
        logger.error("All bridge synthesis attempts failed")
        return 1
    if target_compare > 0 and compare_ok == 0 and compare_fail > 0:
        logger.error("All comparison synthesis attempts failed")
        return 1
    if (bridge_fail > 0 and bridge_ok < target_bridge) or (
        compare_fail > 0 and compare_ok < target_compare
    ):
        logger.warning("Completed with partial failures")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file")
    parser.add_argument(
        "--include-extra-fields",
        action="store_true",
        help="Include provenance / intermediate fields in output JSONL",
    )
    parser.add_argument(
        "--print-llm-io",
        action="store_true",
        help="Print full LLM prompts and responses to stdout and the run log",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    try:
        return run_pipeline(
            config,
            include_extra_fields=args.include_extra_fields,
            print_llm_io=args.print_llm_io,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
