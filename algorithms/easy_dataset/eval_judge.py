#!/usr/bin/env python3
"""Easy Dataset: LLM-as-judge evaluation (upstream short_answer / open_ended)."""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI

from lib.eval_config import EvalConfig, bind_run_output_dir, load_eval_config
from lib.io_utils import (
    append_jsonl,
    fill_prompt_template,
    load_done_ids,
    load_eval_questions_jsonl,
    load_text_prompt,
)
from lib.parse import parse_answer, parse_judge_response

_PROJECT_DIR = Path(__file__).resolve().parent

logger = logging.getLogger(__name__)
_log_lock = threading.Lock()
_write_lock = threading.Lock()

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
FILE_LOG_LEVEL = "DEBUG"
SEED_PREVIEW_MAX_LEN = 60
DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_REASONING_EFFORTS = frozenset({"low", "medium", "high", "minimal", "none"})


@dataclass
class ChatResult:
    content: str
    reasoning: str | None = None


def setup_logging(config: EvalConfig) -> Path:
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


def log_item(index: int, total: int, message: str, *args: Any) -> None:
    with _log_lock:
        logger.info("[%d/%d] " + message, index, total, *args)


def _extract_reasoning(message: Any) -> str | None:
    reasoning = getattr(message, "reasoning", None)
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip()
    if isinstance(reasoning, dict):
        for key in ("content", "text"):
            value = reasoning.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    model_extra = getattr(message, "model_extra", None) or {}
    if isinstance(model_extra, dict):
        for key in ("reasoning", "reasoning_content"):
            value = model_extra.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def chat(
    client: OpenAI,
    *,
    model: str,
    config: EvalConfig,
    prompt: str,
    prompt_name: str,
    print_llm_io: bool,
) -> ChatResult:
    log_llm_io("PROMPT", prompt_name, prompt, enabled=print_llm_io)
    kwargs: dict[str, Any] = {
        "model": model,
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
    reasoning: str | None = None
    if response.choices:
        message = response.choices[0].message
        text = (message.content if message is not None else None) or ""
        if message is not None:
            reasoning = _extract_reasoning(message)
    log_llm_io("RESPONSE", prompt_name, text, enabled=print_llm_io)
    if reasoning:
        log_llm_io("REASONING", prompt_name, reasoning, enabled=print_llm_io)
        return ChatResult(content=text, reasoning=reasoning)
    return ChatResult(content=text, reasoning=None)


def write_record(path: Path, record: dict[str, Any], done: set[str]) -> int:
    record_id = str(record["id"])
    with _write_lock:
        if record_id in done:
            return 0
        append_jsonl(path, record)
        done.add(record_id)
    return 1


def generate_model_answer(
    item: dict[str, Any],
    *,
    config: EvalConfig,
    client: OpenAI,
    template: str,
    print_llm_io: bool,
) -> str:
    prompt = fill_prompt_template(template, question=item["question"])
    raw = chat(
        client,
        model=config.answer_model,
        config=config,
        prompt=prompt,
        prompt_name="eval_answer",
        print_llm_io=print_llm_io,
    )
    return parse_answer(raw.content)


def judge_model_answer(
    item: dict[str, Any],
    model_answer: str,
    *,
    config: EvalConfig,
    client: OpenAI,
    short_template: str,
    open_template: str,
    print_llm_io: bool,
) -> dict[str, Any]:
    qtype = item["question_type"]
    template = short_template if qtype == "short_answer" else open_template
    prompt_name = (
        "judge_short_answer" if qtype == "short_answer" else "judge_open_ended"
    )
    prompt = fill_prompt_template(
        template,
        question=item["question"],
        correct_answer=item["reference_answer"],
        model_answer=model_answer,
    )
    raw = chat(
        client,
        model=config.judge_model,
        config=config,
        prompt=prompt,
        prompt_name=prompt_name,
        print_llm_io=print_llm_io,
    )
    parsed = parse_judge_response(
        raw.content,
        pass_threshold=config.judge_pass_threshold,
    )
    return {
        "score": parsed["score"],
        "is_correct": parsed["is_correct"],
        "reason": parsed["reason"],
        "judge_raw": raw.content,
    }


def process_eval_item(
    item: dict[str, Any],
    *,
    index: int,
    total: int,
    config: EvalConfig,
    client: OpenAI,
    answer_template: str,
    short_template: str,
    open_template: str,
    print_llm_io: bool,
    include_extra_fields: bool,
    done: set[str],
) -> tuple[int, int, dict[str, Any] | None]:
    item_id = item["id"]
    log_item(
        index,
        total,
        "id=%s type=%s preview=%r",
        item_id,
        item["question_type"],
        preview_text(item["question"]),
    )
    if item_id in done:
        log_item(index, total, "id=%s skip existing", item_id)
        return 0, 0, None

    now = datetime.now(timezone.utc).isoformat()
    model_answer = item.get("model_answer")
    answer_source = "provided"

    try:
        if config.eval_mode == "answer_and_judge":
            model_answer = generate_model_answer(
                item,
                config=config,
                client=client,
                template=answer_template,
                print_llm_io=print_llm_io,
            )
            answer_source = "generated"
        elif not model_answer:
            raise ValueError("model_answer missing in judge_only mode")
        judged = judge_model_answer(
            item,
            model_answer,
            config=config,
            client=client,
            short_template=short_template,
            open_template=open_template,
            print_llm_io=print_llm_io,
        )
    except Exception as exc:  # noqa: BLE001
        log_item(index, total, "id=%s error: %s", item_id, exc)
        return 0, 1, None

    record: dict[str, Any] = {
        "id": item_id,
        "question": item["question"],
        "question_type": item["question_type"],
        "reference_answer": item["reference_answer"],
        "model_answer": model_answer,
        "answer_source": answer_source,
        "score": judged["score"],
        "is_correct": judged["is_correct"],
        "reason": judged["reason"],
        "judge_model": config.judge_model,
        "judged_at": now,
    }
    if answer_source == "generated":
        record["answer_model"] = config.answer_model
    if include_extra_fields:
        record["judge_raw"] = judged["judge_raw"]

    wrote = write_record(config.output_files["eval_results"], record, done)
    if wrote:
        log_item(
            index,
            total,
            "id=%s score=%.1f is_correct=%s",
            item_id,
            judged["score"],
            judged["is_correct"],
        )
    return wrote, 0, record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Easy Dataset LLM-as-judge evaluation (short_answer / open_ended)"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_PROJECT_DIR / "io_data/config/eval_quick.yaml",
        help="Path to eval YAML config",
    )
    parser.add_argument(
        "--include-extra-fields",
        action="store_true",
        help="Include raw judge response text in eval_results.jsonl",
    )
    parser.add_argument(
        "--print-llm-io",
        action="store_true",
        help="Print full LLM prompts and responses to stdout and the run log",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = load_eval_config(args.config.resolve())
        config = bind_run_output_dir(config)
    except Exception as exc:  # noqa: BLE001
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    setup_logging(config)
    seed = config.random_seed if config.random_seed is not None else random.randrange(2**31)
    logger.info("run_dir=%s", config.output_dir)
    logger.info(
        "eval_mode=%s judge_model=%s answer_model=%s threshold=%.2f seed=%d",
        config.eval_mode,
        config.judge_model,
        config.answer_model,
        config.judge_pass_threshold,
        seed,
    )

    require_model_answer = config.eval_mode == "judge_only"
    try:
        items = load_eval_questions_jsonl(
            config.eval_questions,
            require_model_answer=require_model_answer,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to load eval questions: %s", exc)
        return 1
    logger.info("loaded %d eval item(s) from %s", len(items), config.eval_questions)

    client = make_client()
    answer_template = load_text_prompt(config.prompt_eval_answer_path)
    short_template = load_text_prompt(config.prompt_judge_short_answer_path)
    open_template = load_text_prompt(config.prompt_judge_open_ended_path)

    done = (
        load_done_ids(config.output_files["eval_results"])
        if config.output_files["eval_results"].exists()
        else set()
    )
    if done:
        logger.info("resume existing eval records=%d", len(done))

    total = len(items)
    written_total = 0
    failures = 0
    scores: list[float] = []

    def _run_one(index: int, item: dict[str, Any]) -> tuple[int, int, dict[str, Any] | None]:
        return process_eval_item(
            item,
            index=index,
            total=total,
            config=config,
            client=client,
            answer_template=answer_template,
            short_template=short_template,
            open_template=open_template,
            print_llm_io=args.print_llm_io,
            include_extra_fields=args.include_extra_fields,
            done=done,
        )

    if config.workers == 1:
        for index, item in enumerate(items, start=1):
            wrote, failed, record = _run_one(index, item)
            written_total += wrote
            failures += failed
            if record is not None and "score" in record:
                scores.append(float(record["score"]))
    else:
        with ThreadPoolExecutor(max_workers=config.workers) as pool:
            futures = {
                pool.submit(_run_one, index, item): item
                for index, item in enumerate(items, start=1)
            }
            for future in as_completed(futures):
                wrote, failed, record = future.result()
                written_total += wrote
                failures += failed
                if record is not None and "score" in record:
                    scores.append(float(record["score"]))

    mean_score = sum(scores) / len(scores) if scores else 0.0
    pass_count = sum(1 for s in scores if s >= config.judge_pass_threshold)
    logger.info(
        "done written=%d failures=%d scored=%d mean_score=%.3f pass_rate=%.3f run_dir=%s",
        written_total,
        failures,
        len(scores),
        mean_score,
        (pass_count / len(scores)) if scores else 0.0,
        config.output_dir,
    )
    logger.info("eval_results=%s", config.output_files["eval_results"].name)

    if written_total == 0 and total > 0 and not done:
        return 1
    if failures > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
