#!/usr/bin/env python3
"""Run MTR-EVAL (4-metric LLM ensemble) on synthesized conversational retrieval samples."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from openai import OpenAI

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.eval_config import MtrEvalConfig, load_eval_config  # noqa: E402
from lib.eval_mtr import evaluate_one_sample, summarize_eval_results  # noqa: E402
from lib.io_utils import load_text_prompt  # noqa: E402

logger = logging.getLogger(__name__)

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
FILE_LOG_LEVEL = "DEBUG"
DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_REASONING_EFFORTS = frozenset({"low", "medium", "high", "minimal", "none"})


def setup_logging(config: MtrEvalConfig) -> Path:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    file_log_path = config.run_log.with_name(
        f"{config.run_log.stem}-{timestamp}{config.run_log.suffix}"
    )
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


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_samples_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Samples JSONL not found: {path}")
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Expected JSON object on line {line_no} of {path}")
            for key in (
                "sample_id",
                "messages",
                "ground_truth_text",
                "ctxs",
            ):
                if key not in record:
                    raise ValueError(f"Line {line_no} of {path} missing '{key}'")
            records.append(record)
    if not records:
        raise ValueError(f"No samples found in {path}")
    return records


def sample_records(
    records: list[dict], *, sample_size: int | None, rng: random.Random
) -> list[dict]:
    if sample_size is None or sample_size >= len(records):
        return list(records)
    return rng.sample(records, sample_size)


def load_templates(config: MtrEvalConfig) -> dict[str, str]:
    return {
        "judge_query_evidence": load_text_prompt(
            config.prompt_judge_query_evidence_path
        ),
        "judge_evidence_completeness": load_text_prompt(
            config.prompt_judge_evidence_completeness_path
        ),
        "judge_answer_faithfulness": load_text_prompt(
            config.prompt_judge_answer_faithfulness_path
        ),
        "judge_answer_quality": load_text_prompt(
            config.prompt_judge_answer_quality_path
        ),
    }


def make_chat(
    client: OpenAI,
    *,
    temperature: float,
    max_tokens: int,
    top_p: float,
    reasoning: Any,
    print_llm_io: bool,
):
    def chat(
        *,
        prompt: str,
        prompt_name: str,
        print_llm_io: bool = print_llm_io,
        system: str | None = None,
        model: str | None = None,
    ) -> str:
        if not model:
            raise ValueError("chat() requires model=")
        log_llm_io("PROMPT", prompt_name, prompt, enabled=print_llm_io)
        if system and print_llm_io:
            log_llm_io("SYSTEM", prompt_name, system, enabled=True)
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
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

    return chat


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MTR-EVAL: audit synthesized conversational retrieval samples"
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to eval YAML config (e.g. io_data/config/eval_quick.yaml)",
    )
    parser.add_argument(
        "--print-llm-io",
        action="store_true",
        help="Log full LLM prompts and responses",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_eval_config(args.config)
    except (OSError, ValueError) as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    log_path = setup_logging(config)
    logger.info("MTR-EVAL start config=%s log=%s", args.config, log_path)
    logger.info("Judge models: %s", ", ".join(config.judge_models))

    seed = config.random_seed
    if seed is None:
        seed = random.SystemRandom().randint(0, 2**31 - 1)
        logger.info("Generated random_seed=%d", seed)
    else:
        logger.info("Using random_seed=%d", seed)
    rng = random.Random(seed)

    try:
        samples = load_samples_jsonl(config.samples)
        samples = sample_records(samples, sample_size=config.sample_size, rng=rng)
        templates = load_templates(config)
    except (OSError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    logger.info("Evaluating %d sample(s) from %s", len(samples), config.samples)

    try:
        client = make_client()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    chat = make_chat(
        client,
        temperature=config.judge_temperature,
        max_tokens=config.max_tokens,
        top_p=config.top_p,
        reasoning=config.reasoning,
        print_llm_io=args.print_llm_io,
    )

    details: list[dict] = []
    failures = 0
    for i, sample in enumerate(samples, start=1):
        logger.info(
            "Eval %d/%d sample_id=%s",
            i,
            len(samples),
            sample.get("sample_id"),
        )
        result = evaluate_one_sample(
            sample,
            judge_models=config.judge_models,
            templates=templates,
            chat=chat,
            max_candidate_docs=config.max_candidate_docs,
            max_llm_retries=config.max_llm_retries,
            rng=rng,
            print_llm_io=args.print_llm_io,
        )
        if result is None:
            failures += 1
            logger.warning("  failed (all judges skipped or parse error)")
            continue
        details.append(result)
        scores = result["scores"]
        logger.info(
            "  Q-E=%.2f Comp=%.2f (rate=%.2f) Faith=%.2f Qual=%.2f models=%d skipped=%s",
            scores["query_evidence_alignment"],
            scores["evidence_completeness_scaled"],
            scores["evidence_completeness"],
            scores["answer_faithfulness"],
            scores["answer_quality"],
            result["num_models"],
            result["skipped_models"] or "[]",
        )

    summary = summarize_eval_results(details)
    summary["failures"] = failures
    summary["judge_models"] = list(config.judge_models)
    summary["random_seed"] = seed
    summary["samples_path"] = str(config.samples)
    payload = {"summary": summary, "details": details}

    write_json(config.eval_output, payload)
    write_jsonl(config.eval_output.with_suffix(".jsonl"), details)
    logger.info(
        "MTR-EVAL done: n=%d Q-E=%.3f Comp=%.3f (rate=%.3f) Faith=%.3f Qual=%.3f "
        "mean=%.3f failures=%d -> %s",
        summary["num_samples"],
        summary["query_evidence_alignment"],
        summary["evidence_completeness_scaled"],
        summary["evidence_completeness"],
        summary["answer_faithfulness"],
        summary["answer_quality"],
        summary["mean_score"],
        failures,
        config.eval_output,
    )
    return 1 if failures and not details else 0


if __name__ == "__main__":
    raise SystemExit(main())
