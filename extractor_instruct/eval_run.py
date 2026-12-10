#!/usr/bin/env python3
"""Separate AirQA 19-function grading harness (not part of synthesis)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

from lib.eval_config import EvalConfig, bind_eval_output_dir, load_eval_config
from lib.grading import (
    ObjectiveOnlySkip,
    configure_llm_judge,
    evaluate_airqa,
)
from lib.io_utils import append_jsonl, load_jsonl

logger = logging.getLogger(__name__)

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
FILE_LOG_LEVEL = "DEBUG"
DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_REASONING_EFFORTS = frozenset({"low", "medium", "high", "minimal", "none"})
_PROJECT_DIR = Path(__file__).resolve().parent


def setup_logging(config: EvalConfig) -> Path:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)

    console = logging.StreamHandler()
    console.setLevel(getattr(logging, LOG_LEVEL.upper()))
    console.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root.addHandler(console)

    # mode="a": mode="w" truncates on Python 3.9 when httpx logs after logging.shutdown()
    file_handler = logging.FileHandler(config.run_log, mode="a", encoding="utf-8")
    file_handler.setLevel(getattr(logging, FILE_LOG_LEVEL.upper()))
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    root.addHandler(file_handler)
    return config.run_log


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Grade predictions with AirQA's 19 instance-level evaluators."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=_PROJECT_DIR / "io_data" / "config" / "eval_quick.yaml",
        help="Path to eval YAML config",
    )
    parser.add_argument(
        "--self-grade",
        action="store_true",
        help="Score gold.answer against itself (ignore pred file)",
    )
    parser.add_argument(
        "--enable-llm",
        action="store_true",
        help="Allow LLM judges (overrides objective_only=true in config)",
    )
    parser.add_argument(
        "--print-llm-io",
        action="store_true",
        help="Dump LLM judge prompts/responses",
    )
    return parser.parse_args()


def log_llm_io(kind: str, prompt_name: str, text: str, *, enabled: bool) -> None:
    if not enabled:
        return
    stage = prompt_name.upper()
    logger.info("=== %s %s BEGIN ===\n%s\n=== %s %s END ===", stage, kind, text, stage, kind)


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


def make_judge_chat_fn(
    client: OpenAI,
    config: EvalConfig,
    *,
    print_llm_io: bool,
) -> Callable[..., str]:
    def chat_fn(*, prompt: str, system: str | None = None, prompt_name: str) -> str:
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


def index_by_uuid(rows: list[dict[str, Any]], *, label: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        uuid = row.get("uuid")
        if not isinstance(uuid, str) or not uuid:
            raise ValueError(f"{label} row missing uuid")
        if uuid in indexed:
            raise ValueError(f"Duplicate uuid in {label}: {uuid}")
        indexed[uuid] = row
    return indexed


def format_summary(stats: dict[str, dict[str, float | int]]) -> str:
    lines = [
        f"{'Bucket':<24} {'Count':>6} {'Correct':>8} {'Score':>8}",
        "-" * 50,
    ]
    keys = sorted(k for k in stats if k != "all") + (["all"] if "all" in stats else [])
    for key in keys:
        row = stats[key]
        lines.append(
            f"{key:<24} {int(row['count']):>6} {int(row['correct']):>8} {float(row['score']):>8.3f}"
        )
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    try:
        config = bind_eval_output_dir(load_eval_config(args.config.resolve()))
    except (OSError, ValueError) as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    setup_logging(config)
    logger.info("Eval output dir: %s", config.output_dir)
    logger.info("Log file: %s", config.run_log)

    self_grade = bool(args.self_grade or config.self_grade)
    objective_only = bool(config.objective_only) and not args.enable_llm
    logger.info(
        "objective_only=%s self_grade=%s model=%s",
        objective_only,
        self_grade,
        config.model,
    )

    try:
        gold_rows = load_jsonl(config.gold)
    except (OSError, ValueError) as exc:
        logger.error("Failed to load gold: %s", exc)
        return 1

    gold_by_id = index_by_uuid(gold_rows, label="gold")

    if self_grade:
        pred_by_id = {
            uuid: {"uuid": uuid, "answer": gold.get("answer")}
            for uuid, gold in gold_by_id.items()
        }
    else:
        try:
            pred_rows = load_jsonl(config.pred)
        except (OSError, ValueError) as exc:
            logger.error("Failed to load pred: %s", exc)
            return 1
        pred_by_id = index_by_uuid(pred_rows, label="pred")
        missing = sorted(set(gold_by_id) - set(pred_by_id))
        extra = sorted(set(pred_by_id) - set(gold_by_id))
        if missing:
            logger.error("Pred missing uuids: %s", missing)
            return 1
        if extra:
            logger.warning("Pred has extra uuids (ignored): %s", extra)

    if not objective_only:
        client = make_client()
        configure_llm_judge(
            make_judge_chat_fn(client, config, print_llm_io=args.print_llm_io),
            model=config.model,
            temperature=config.temperature,
        )
    else:
        configure_llm_judge(None, model=config.model, temperature=config.temperature)

    stats: dict[str, dict[str, float | int]] = defaultdict(
        lambda: {"score": 0.0, "count": 0, "correct": 0}
    )
    scored = 0
    skipped = 0

    for uuid, gold in gold_by_id.items():
        pred = pred_by_id[uuid]
        pred_answer = pred.get("answer")
        eval_func = (gold.get("evaluator") or {}).get("eval_func", "?")
        try:
            score = evaluate_airqa(
                pred_answer, gold, objective_only=objective_only
            )
        except ObjectiveOnlySkip as exc:
            skipped += 1
            logger.warning("Skip LLM evaluator for %s (%s)", uuid, exc)
            append_jsonl(
                config.scores_output,
                {
                    "uuid": uuid,
                    "score": None,
                    "skipped": True,
                    "reason": f"objective_only:{exc}",
                    "eval_func": eval_func,
                    "pred": pred_answer,
                },
            )
            continue
        except Exception as exc:
            logger.error("Failed %s: %s", uuid, exc)
            score = 0.0

        scored += 1
        buckets = ["all"]
        tags = gold.get("tags") or []
        if isinstance(tags, list):
            buckets.extend(str(t) for t in tags)
        for bucket in buckets:
            stats[bucket]["count"] = int(stats[bucket]["count"]) + 1
            stats[bucket]["correct"] = int(stats[bucket]["correct"]) + int(score)
        logger.info(
            "uuid=%s eval_func=%s score=%.1f pred=%r",
            uuid,
            eval_func,
            score,
            pred_answer if not isinstance(pred_answer, str) or len(pred_answer) < 80 else pred_answer[:77] + "...",
        )
        append_jsonl(
            config.scores_output,
            {
                "uuid": uuid,
                "score": score,
                "skipped": False,
                "eval_func": eval_func,
                "pred": pred_answer,
            },
        )

    for bucket, row in stats.items():
        count = int(row["count"])
        correct = int(row["correct"])
        row["score"] = (correct / count) if count else 0.0

    summary = format_summary(dict(stats))
    config.summary_output.write_text(summary + "\n", encoding="utf-8")
    logger.info("Scored=%d skipped=%d\n%s", scored, skipped, summary)
    logger.info(
        "Done. scores=%s summary=%s",
        config.scores_output,
        config.summary_output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
