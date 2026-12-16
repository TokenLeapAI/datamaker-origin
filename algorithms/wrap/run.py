#!/usr/bin/env python3
"""WRAP: Web Rephrase Augmented Pre-training data synthesis (minimal quick run)."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.config import WrapConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.filter import remove_unwanted_part  # noqa: E402
from lib.io_utils import (  # noqa: E402
    append_jsonl,
    fill_prompt_template,
    load_done_rephrase_keys,
    load_jsonl_records,
    load_seed_jsonl,
    load_text_prompt,
)
from lib.mix import build_mixture  # noqa: E402
from lib.rephrase import (  # noqa: E402
    assign_styles,
    parse_rephrase_response,
    preview_text,
)
from lib.truncate import truncate_to_max_tokens, whitespace_token_count  # noqa: E402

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

MINIMUM_SYNTHETIC_KEYS = ("id", "style", "text", "source_id")
EXTRA_SYNTHETIC_KEYS = ("model", "generated_at", "source_text")
MINIMUM_MIXTURE_KEYS = ("id", "text", "source_type")
EXTRA_MIXTURE_KEYS = ("style", "source_id")


def setup_logging(config: WrapConfig) -> Path:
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


def log_item(index: int, total: int, message: str, *args: Any) -> None:
    with _log_lock:
        logger.info("[%d/%d] " + message, index, total, *args)


def project_record(
    record: dict,
    keys: tuple[str, ...],
    extra: tuple[str, ...],
    *,
    include_extra: bool,
) -> dict:
    projected = {key: record[key] for key in keys}
    if include_extra:
        for key in extra:
            if key in record:
                projected[key] = record[key]
    return projected


def chat(
    client: OpenAI,
    *,
    prompt: str,
    config: WrapConfig,
    prompt_name: str,
    print_llm_io: bool,
) -> str:
    log_llm_io("PROMPT", prompt_name, prompt, enabled=print_llm_io)
    kwargs: dict[str, Any] = {
        "model": config.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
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


def rephrase_one(
    *,
    client: OpenAI,
    config: WrapConfig,
    assignment: dict[str, Any],
    prompt_templates: dict[str, str],
    index: int,
    total: int,
    print_llm_io: bool,
    include_extra_fields: bool,
) -> dict | None:
    doc_id = assignment["id"]
    style = assignment["style"]
    source_text = assignment["text"]
    template = prompt_templates[style]
    prompt = fill_prompt_template(template, text=source_text)

    log_item(
        index,
        total,
        "rephrase id=%s style=%s preview=%r",
        doc_id,
        style,
        preview_text(source_text, max_len=SEED_PREVIEW_MAX_LEN),
    )
    try:
        raw = chat(
            client,
            prompt=prompt,
            config=config,
            prompt_name=style,
            print_llm_io=print_llm_io,
        )
        synthetic = parse_rephrase_response(raw, source_text=source_text)
        filtered = remove_unwanted_part(synthetic)
        if filtered is None:
            raise ValueError("Appendix B filter discarded paraphrase (unwanted keywords)")
        synthetic = filtered
    except Exception as exc:
        log_item(index, total, "FAILED id=%s style=%s: %s", doc_id, style, exc)
        return None

    record = {
        "id": f"{doc_id}__{style}",
        "style": style,
        "text": synthetic,
        "source_id": doc_id,
        "source_text": source_text,
        "model": config.model,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    projected = project_record(
        record,
        MINIMUM_SYNTHETIC_KEYS,
        EXTRA_SYNTHETIC_KEYS,
        include_extra=include_extra_fields,
    )
    with _write_lock:
        append_jsonl(config.synthetic_output, projected)
    log_item(index, total, "OK id=%s style=%s chars=%d", doc_id, style, len(synthetic))
    return record


def run_pipeline(config: WrapConfig, *, print_llm_io: bool, include_extra_fields: bool) -> int:
    logger.info("Stage 1: load web documents")
    web_docs = load_seed_jsonl(config.web_docs)
    logger.info("Loaded web_docs=%d from %s", len(web_docs), config.web_docs)

    logger.info("Stage 2: truncate to max_input_tokens=%d", config.max_input_tokens)
    truncated_docs: list[dict] = []
    for doc in web_docs:
        original_tokens = whitespace_token_count(doc["text"])
        truncated = truncate_to_max_tokens(doc["text"], max_tokens=config.max_input_tokens)
        new_tokens = whitespace_token_count(truncated)
        if new_tokens < original_tokens:
            logger.info(
                "Truncated id=%s tokens %d -> %d",
                doc["id"],
                original_tokens,
                new_tokens,
            )
        truncated_docs.append({**doc, "text": truncated})

    logger.info("Stage 3: assign rephrase styles")
    assignments = assign_styles(
        truncated_docs,
        styles=config.styles,
        styles_per_doc=config.styles_per_doc,
    )
    logger.info(
        "Assignments=%d styles=%s styles_per_doc=%d",
        len(assignments),
        config.styles,
        config.styles_per_doc,
    )

    done = load_done_rephrase_keys(config.synthetic_output)
    pending = [a for a in assignments if (a["id"], a["style"]) not in done]
    logger.info(
        "Stage 4+5: rephrase+filter pending=%d already_done=%d output=%s",
        len(pending),
        len(done),
        config.synthetic_output,
    )

    prompt_templates = {
        name: load_text_prompt(path) for name, path in config.style_prompt_paths.items()
    }
    for name in config.styles:
        if name not in prompt_templates:
            raise ValueError(f"Missing prompt template for style '{name}'")

    successes = 0
    failures = 0

    if pending:
        client = make_client()
        total = len(pending)

        def _work(item: tuple[int, dict[str, Any]]) -> dict | None:
            idx, assignment = item
            return rephrase_one(
                client=client,
                config=config,
                assignment=assignment,
                prompt_templates=prompt_templates,
                index=idx,
                total=total,
                print_llm_io=print_llm_io,
                include_extra_fields=include_extra_fields,
            )

        indexed = list(enumerate(pending, start=1))
        if config.workers > 1 and len(indexed) > 1:
            with ThreadPoolExecutor(max_workers=config.workers) as executor:
                futures = [executor.submit(_work, item) for item in indexed]
                for fut in as_completed(futures):
                    result = fut.result()
                    if result is None:
                        failures += 1
                    else:
                        successes += 1
        else:
            for item in indexed:
                result = _work(item)
                if result is None:
                    failures += 1
                else:
                    successes += 1
    else:
        logger.info("No pending rephrase work; using existing synthetic output")

    synthetic_for_mix = [
        r
        for r in load_jsonl_records(config.synthetic_output)
        if isinstance(r.get("text"), str) and r.get("text", "").strip()
    ]

    logger.info(
        "Stage 4+5 done: new_ok=%d new_fail=%d synthetic_total=%d",
        successes,
        failures,
        len(synthetic_for_mix),
    )

    if not synthetic_for_mix and pending:
        logger.error("All rephrase attempts failed; no synthetic output")
        return 1
    if not synthetic_for_mix:
        logger.error("No synthetic documents available for mixing")
        return 1

    logger.info(
        "Stage 6: mix real+synthetic ratio_real=%.2f ratio_synthetic=%.2f",
        config.real_mix_ratio,
        config.synthetic_mix_ratio,
    )
    mixture = build_mixture(
        real_docs=truncated_docs,
        synthetic_docs=synthetic_for_mix,
        real_ratio=config.real_mix_ratio,
        synthetic_ratio=config.synthetic_mix_ratio,
    )
    config.mixture_output.parent.mkdir(parents=True, exist_ok=True)
    if config.mixture_output.exists():
        config.mixture_output.unlink()
    for rec in mixture:
        projected = project_record(
            rec,
            MINIMUM_MIXTURE_KEYS,
            EXTRA_MIXTURE_KEYS,
            include_extra=include_extra_fields,
        )
        append_jsonl(config.mixture_output, projected)
    real_n = sum(1 for r in mixture if r["source_type"] == "real")
    syn_n = sum(1 for r in mixture if r["source_type"] == "synthetic")
    logger.info(
        "Mixture written n=%d real=%d (%.0f%%) synthetic=%d (%.0f%%) -> %s",
        len(mixture),
        real_n,
        100.0 * real_n / max(len(mixture), 1),
        syn_n,
        100.0 * syn_n / max(len(mixture), 1),
        config.mixture_output,
    )

    if failures and successes == 0 and pending:
        return 1
    if failures and successes:
        logger.warning("Partial failure: %d succeeded, %d failed", successes, failures)
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file")
    parser.add_argument(
        "--print-llm-io",
        action="store_true",
        help="Print full LLM prompts and responses to stdout and the run log (off by default)",
    )
    parser.add_argument(
        "--include-extra-fields",
        action="store_true",
        help="Include provenance fields (model, generated_at, source_text) in outputs",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    config = bind_run_output_dir(config)
    file_log_path = setup_logging(config)
    logger.info("WRAP quick run starting")
    logger.info("Config: %s", args.config.resolve())
    logger.info("Output dir: %s", config.output_dir)
    logger.info("Run log file: %s", file_log_path)
    logger.info("print_llm_io=%s include_extra_fields=%s", args.print_llm_io, args.include_extra_fields)

    try:
        return run_pipeline(
            config,
            print_llm_io=args.print_llm_io,
            include_extra_fields=args.include_extra_fields,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
