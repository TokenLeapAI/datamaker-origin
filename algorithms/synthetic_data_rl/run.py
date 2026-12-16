#!/usr/bin/env python3
"""Synthetic Data RL: knowledge-guided synthesis + difficulty adapt + selection."""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.config import SyntheticDataRLConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.difficulty import adapt_difficulty, classify_sample  # noqa: E402
from lib.generate import generate_initial_samples  # noqa: E402
from lib.io_utils import (  # noqa: E402
    load_demo_examples,
    load_passage_corpus,
    load_task_definition,
    load_text_prompt,
    write_json,
    write_jsonl,
    write_text,
)
from lib.retrieve import retrieve_passages  # noqa: E402
from lib.score_select import score_sample, select_high_potential  # noqa: E402

logger = logging.getLogger(__name__)

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
FILE_LOG_LEVEL = "DEBUG"
SEED_PREVIEW_MAX_LEN = 80
DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_REASONING_EFFORTS = frozenset({"low", "medium", "high", "minimal", "none"})

MINIMUM_OUTPUT_KEYS = (
    "input",
    "output",
    "source",
    "pass_rate",
    "selected_rank",
)
EXTRA_OUTPUT_KEYS = (
    "model",
    "generated_at",
    "domain",
    "passage_preview",
    "vote_answer",
    "difficulty_status",
    "parent_input",
)


def setup_logging(config: SyntheticDataRLConfig) -> Path:
    """Write the run log under the already-bound per-run output dir."""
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


def preview_text(text: str, *, max_len: int = SEED_PREVIEW_MAX_LEN) -> str:
    stripped = text.strip()
    if len(stripped) <= max_len:
        return stripped
    return stripped[:max_len] + "..."


def log_llm_io(kind: str, prompt_name: str, text: str, *, enabled: bool) -> None:
    if not enabled:
        return
    stage = prompt_name.upper()
    logger.info("=== %s %s BEGIN ===\n%s\n=== %s %s END ===", stage, kind, text, stage, kind)


def project_output_record(record: dict, *, include_extra_fields: bool) -> dict:
    projected = {key: record[key] for key in MINIMUM_OUTPUT_KEYS if key in record}
    if include_extra_fields:
        for key in EXTRA_OUTPUT_KEYS:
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
    top_p: float,
    reasoning: Any,
    prompt_name: str,
    print_llm_io: bool,
) -> str:
    log_llm_io("PROMPT", prompt_name, prompt, enabled=print_llm_io)
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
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


def build_chat_fn(
    client: OpenAI,
    *,
    model: str,
    temperature: float,
    max_tokens: int,
    top_p: float,
    reasoning: Any,
    print_llm_io: bool,
    prompt_name: str,
):
    def _chat(prompt: str) -> str:
        return chat(
            client,
            prompt=prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            reasoning=reasoning,
            prompt_name=prompt_name,
            print_llm_io=print_llm_io,
        )

    return _chat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Synthetic Data RL data curation / synthesis (minimal quick run)"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_PROJECT_DIR / "io_data/config/quick.yaml",
        help="Path to YAML config",
    )
    parser.add_argument(
        "--include-extra-fields",
        action="store_true",
        help="Include provenance fields in selected.jsonl",
    )
    parser.add_argument(
        "--print-llm-io",
        action="store_true",
        help="Print full LLM prompts and responses to stdout and run log",
    )
    return parser.parse_args()


def run(config: SyntheticDataRLConfig, *, include_extra_fields: bool, print_llm_io: bool) -> None:
    config = bind_run_output_dir(config)
    file_log_path = setup_logging(config)
    seed = config.random_seed if config.random_seed is not None else random.randrange(1 << 30)
    rng = random.Random(seed)
    logger.info("Output dir: %s", config.output_dir)
    logger.info("Run log: %s", file_log_path)
    logger.info("Random seed: %s", seed)

    task = load_task_definition(config.task_definition)
    demos = load_demo_examples(config.demo_examples)
    corpus = load_passage_corpus(config.passages_dir)
    logger.info(
        "Loaded task=%s demos=%d passages=%d",
        task["task_name"],
        len(demos),
        len(corpus),
    )

    config.output_dir.mkdir(parents=True, exist_ok=True)
    client = make_client()

    domain_template = load_text_prompt(config.prompt_domain_keyword_path)
    synonyms_template = load_text_prompt(config.prompt_synonyms_path)
    pattern_template = load_text_prompt(config.prompt_pattern_summary_path)
    generate_template = load_text_prompt(config.prompt_generate_sample_path)
    harder_template = load_text_prompt(config.prompt_make_harder_path)
    easier_template = load_text_prompt(config.prompt_make_easier_path)

    instructor_chat = build_chat_fn(
        client,
        model=config.instructor_model,
        temperature=config.instructor_temperature,
        max_tokens=config.max_tokens,
        top_p=config.top_p,
        reasoning=config.reasoning,
        print_llm_io=print_llm_io,
        prompt_name="instructor",
    )
    classify_chat = build_chat_fn(
        client,
        model=config.base_model,
        temperature=config.base_classify_temperature,
        max_tokens=config.max_tokens,
        top_p=config.top_p,
        reasoning=config.reasoning,
        print_llm_io=print_llm_io,
        prompt_name="base_classify",
    )
    score_chat = build_chat_fn(
        client,
        model=config.base_model,
        temperature=config.base_score_temperature,
        max_tokens=config.max_tokens,
        top_p=config.top_p,
        reasoning=config.reasoning,
        print_llm_io=print_llm_io,
        prompt_name="base_score",
    )

    # Stage 2: domain keyword
    logger.info("Stage 2: extract domain keyword")
    domain_prompt = domain_template.replace(
        "{task_description}", task["task_description"]
    ).replace("{demos}", str(demos) if demos else "[]")
    domain = instructor_chat(domain_prompt).strip().splitlines()[0].strip().strip("\"'")
    logger.info("Domain keyword: %s", domain)

    # Stage 3: retrieval
    logger.info("Stage 3: synonym expand + BM25 retrieve")
    synonyms_prompt = synonyms_template.replace("{domain}", domain)
    keywords, passages, ranked = retrieve_passages(
        domain=domain,
        documents=corpus,
        top_k=config.passage_top_k,
        synonyms_prompt=synonyms_prompt,
        chat_fn=instructor_chat,
    )
    write_json(
        config.output_dir / "keywords.json",
        {"domain": domain, "keywords": keywords},
    )
    write_jsonl(
        config.output_dir / "retrieved_passages.jsonl",
        [
            {"rank": i + 1, "score": score, "text": text}
            for i, (text, score) in enumerate(ranked)
        ],
    )

    # Stage 4: pattern summary
    pattern: str | None = None
    if demos:
        logger.info("Stage 4: summarize sample pattern")
        pattern_prompt = (
            pattern_template.replace("{task_description}", task["task_description"])
            .replace("{input_format}", task["input_format"])
            .replace("{output_format}", task["output_format"])
            .replace("{demos}", str(demos))
        )
        pattern = instructor_chat(pattern_prompt).strip()
        write_text(config.output_dir / "pattern.txt", pattern + "\n")
        logger.info("Pattern preview: %s", preview_text(pattern))
    else:
        logger.info("Stage 4: skipped (no demos)")
        write_text(config.output_dir / "pattern.txt", "")

    # Stage 5: initial generation
    logger.info("Stage 5: generate %d initial samples + majority vote", config.num_initial)
    initial = generate_initial_samples(
        num_initial=config.num_initial,
        passages=passages,
        demos=demos,
        pattern=pattern,
        generate_prompt_template=generate_template,
        task_description=task["task_description"],
        input_format=task["input_format"],
        output_format=task["output_format"],
        majority_votes=config.majority_votes,
        chat_fn=instructor_chat,
        vote_chat_fn=instructor_chat,
        rng=rng,
    )
    write_jsonl(config.output_dir / "initial.jsonl", initial)

    # Stage 6: classify + adapt
    logger.info("Stage 6: classify difficulty and adapt")
    classified = [
        classify_sample(
            sample=sample,
            output_instruction=task["output_format"],
            chat_fn=classify_chat,
        )
        for sample in initial
    ]
    write_jsonl(config.output_dir / "classified.jsonl", classified)
    solved = sum(1 for s in classified if s["difficulty_status"] == "solved")
    unsolved = len(classified) - solved
    logger.info("Classified: solved=%d unsolved=%d", solved, unsolved)

    adapted = adapt_difficulty(
        classified=classified,
        harder_prompt=harder_template,
        easier_prompt=easier_template,
        output_instruction=task["output_format"],
        majority_votes=config.majority_votes,
        chat_fn=instructor_chat,
        vote_chat_fn=instructor_chat,
        rng=rng,
    )
    write_jsonl(config.output_dir / "adapted.jsonl", adapted)

    pool = [*initial, *adapted]
    logger.info(
        "Concatenated pool size=%d (initial=%d adapted=%d)",
        len(pool),
        len(initial),
        len(adapted),
    )

    # Stage 7: score + select
    logger.info(
        "Stage 7: score with L=%d samples; select M=%d",
        config.scoring_samples,
        config.num_selected,
    )
    scored = [
        score_sample(
            sample=sample,
            output_instruction=task["output_format"],
            scoring_samples=config.scoring_samples,
            chat_fn=score_chat,
        )
        for sample in pool
    ]
    write_jsonl(config.output_dir / "scored.jsonl", scored)
    for sample in scored:
        logger.info(
            "Scored source=%s pass_rate=%.3f input=%s",
            sample.get("source"),
            sample["pass_rate"],
            preview_text(sample["input"]),
        )

    selected, note = select_high_potential(scored, num_selected=config.num_selected)
    now = datetime.now(timezone.utc).isoformat()
    final_rows = []
    for sample in selected:
        row = dict(sample)
        row["domain"] = domain
        row["model"] = config.base_model
        row["generated_at"] = now
        final_rows.append(project_output_record(row, include_extra_fields=include_extra_fields))
    write_jsonl(config.output, final_rows)
    write_json(
        config.output_dir / "selection_summary.json",
        {
            "note": note,
            "num_scored": len(scored),
            "num_selected": len(final_rows),
            "pass_rates": [r.get("pass_rate") for r in final_rows],
        },
    )
    logger.info("Wrote %d selected samples -> %s (%s)", len(final_rows), config.output, note)
    logger.info("Done.")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run(
        config,
        include_extra_fields=args.include_extra_fields,
        print_llm_io=args.print_llm_io,
    )


if __name__ == "__main__":
    main()
