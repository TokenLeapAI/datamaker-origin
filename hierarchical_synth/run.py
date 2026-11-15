#!/usr/bin/env python3
"""hierarchical_synth: Hierarchical Synthetic Data Generation for long-context instruction data."""

from __future__ import annotations

import argparse
import logging
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.chunk import whitespace_token_count  # noqa: E402
from lib.config import HierarchicalSynthConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.diverse import generate_diverse_qas  # noqa: E402
from lib.hierarchical import generate_hierarchical_qas  # noqa: E402
from lib.io_utils import (  # noqa: E402
    append_jsonl,
    load_done_doc_ids,
    load_jsonl_records,
    load_seed_jsonl,
    load_text_prompt,
)
from lib.multidoc import assemble_multidoc_conversation  # noqa: E402
from lib.parse_qa import strip_code_fences  # noqa: E402
from lib.summarize import (  # noqa: E402
    apply_medium_summary,
    apply_small_summary,
    build_hierarchy,
    make_summary_prompt,
    preview_text,
)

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

MINIMUM_PER_DOC_KEYS = (
    "id",
    "text",
    "full_summary",
    "hierarchical_qas",
    "diverse_qas",
    "multi_hop_qas",
)
EXTRA_PER_DOC_KEYS = ("title", "model", "generated_at", "medium_chunk_count", "small_chunk_count")
MINIMUM_CONV_KEYS = ("id", "doc_ids", "conversations")
EXTRA_CONV_KEYS = ("model", "generated_at", "full_summaries")


def setup_logging(config: HierarchicalSynthConfig) -> Path:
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
    config: HierarchicalSynthConfig,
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


def summarize_document(
    *,
    client: OpenAI,
    config: HierarchicalSynthConfig,
    seed: dict[str, Any],
    prompt_templates: dict[str, str],
    print_llm_io: bool,
    index: int,
    total: int,
) -> tuple[Any, int, int]:
    doc = build_hierarchy(
        doc_id=seed["id"],
        text=seed["text"],
        small_chunk_tokens=config.small_chunk_tokens,
        medium_chunk_tokens=config.medium_chunk_tokens,
        title=seed.get("title") or "",
    )
    successes = 0
    failures = 0

    def _summ(text: str, word_limit: int, label: str) -> str:
        nonlocal successes, failures
        prompt = make_summary_prompt(
            prompt_templates["summarize"],
            chunk=text,
            word_limit=word_limit,
        )
        try:
            raw = chat(
                client,
                prompt=prompt,
                config=config,
                prompt_name="summarize",
                print_llm_io=print_llm_io,
            )
            summary = strip_code_fences(raw).strip()
            if not summary:
                raise ValueError("empty summary")
            successes += 1
            return summary
        except Exception as exc:
            failures += 1
            log_item(index, total, "summary FAILED %s: %s", label, exc)
            return ""

    log_item(
        index,
        total,
        "summarize id=%s tokens=%d mediums=%d preview=%r",
        doc.doc_id,
        whitespace_token_count(doc.text),
        len(doc.medium_chunks),
        preview_text(doc.text, max_len=SEED_PREVIEW_MAX_LEN),
    )

    for m_i, medium in enumerate(doc.medium_chunks):
        for s_i, small in enumerate(medium.small_chunks):
            summary = _summ(
                small.text,
                config.summary_word_limit_small,
                f"small m{m_i}/s{s_i}",
            )
            apply_small_summary(doc, m_i, s_i, summary)
        medium_summary = _summ(
            medium.text,
            config.summary_word_limit_medium,
            f"medium m{m_i}",
        )
        apply_medium_summary(doc, m_i, medium_summary)

    doc.full_summary = _summ(
        doc.text,
        config.summary_word_limit_global,
        "global",
    )
    return doc, successes, failures


def process_document(
    *,
    client: OpenAI,
    config: HierarchicalSynthConfig,
    seed: dict[str, Any],
    prompt_templates: dict[str, str],
    print_llm_io: bool,
    include_extra_fields: bool,
    index: int,
    total: int,
    rng: random.Random,
) -> dict | None:
    try:
        doc, sum_ok, sum_fail = summarize_document(
            client=client,
            config=config,
            seed=seed,
            prompt_templates=prompt_templates,
            print_llm_io=print_llm_io,
            index=index,
            total=total,
        )
        if not doc.full_summary.strip():
            raise ValueError("global summary missing; cannot continue hierarchical generation")

        def _chat(prompt: str, prompt_name: str) -> str:
            return chat(
                client,
                prompt=prompt,
                config=config,
                prompt_name=prompt_name,
                print_llm_io=print_llm_io,
            )

        def _on(msg: str) -> None:
            log_item(index, total, "%s", msg)

        hierarchical_qas, multi_hop_qas, h_ok, h_fail = generate_hierarchical_qas(
            doc,
            n_questions=config.n_hierarchical_questions,
            prompt_templates=prompt_templates,
            chat=_chat,
            rng=rng,
            multi_hop_prob=config.multi_hop_prob,
            on_item=_on,
        )
        diverse_qas, d_ok, d_fail = generate_diverse_qas(
            doc,
            n_questions=config.n_diverse_questions,
            prompt_templates=prompt_templates,
            chat=_chat,
            rng=rng,
            on_item=_on,
        )

        small_count = sum(len(m.small_chunks) for m in doc.medium_chunks)
        record = {
            "id": doc.doc_id,
            "title": doc.title,
            "text": doc.text,
            "full_summary": doc.full_summary,
            "hierarchical_qas": hierarchical_qas,
            "diverse_qas": diverse_qas,
            "multi_hop_qas": multi_hop_qas,
            "medium_chunk_count": len(doc.medium_chunks),
            "small_chunk_count": small_count,
            "model": config.model,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "_stats": {
                "sum_ok": sum_ok,
                "sum_fail": sum_fail,
                "qa_ok": h_ok + d_ok,
                "qa_fail": h_fail + d_fail,
            },
        }
        projected = project_record(
            record,
            MINIMUM_PER_DOC_KEYS,
            EXTRA_PER_DOC_KEYS,
            include_extra=include_extra_fields,
        )
        with _write_lock:
            append_jsonl(config.per_doc_output, projected)
        log_item(
            index,
            total,
            "OK id=%s hier=%d diverse=%d multi=%d sum_fail=%d qa_fail=%d",
            doc.doc_id,
            len(hierarchical_qas),
            len(diverse_qas),
            len(multi_hop_qas),
            sum_fail,
            h_fail + d_fail,
        )
        return record
    except Exception as exc:
        log_item(index, total, "FAILED id=%s: %s", seed["id"], exc)
        return None


def run_pipeline(config: HierarchicalSynthConfig, *, print_llm_io: bool, include_extra_fields: bool) -> int:
    rng = random.Random(config.seed)
    prompt_templates = {
        name: load_text_prompt(path) for name, path in config.prompt_paths.items()
    }

    logger.info("Stage 1: load documents")
    seeds = load_seed_jsonl(config.documents)
    logger.info("Loaded documents=%d from %s", len(seeds), config.documents)

    done = load_done_doc_ids(config.per_doc_output)
    pending = [s for s in seeds if s["id"] not in done]
    logger.info(
        "Stage 2-5: split/summarize/QA pending=%d already_done=%d output=%s",
        len(pending),
        len(done),
        config.per_doc_output,
    )
    logger.info(
        "Chunk tokens small=%d medium=%d | n_hier=%d n_diverse=%d multi_hop_prob=%.2f",
        config.small_chunk_tokens,
        config.medium_chunk_tokens,
        config.n_hierarchical_questions,
        config.n_diverse_questions,
        config.multi_hop_prob,
    )

    successes = 0
    failures = 0
    if pending:
        client = make_client()
        total = len(pending)

        def _work(item: tuple[int, dict[str, Any]]) -> dict | None:
            idx, seed = item
            # Per-worker RNG derived from seed + doc id for reproducibility-ish under threads.
            local_rng = random.Random(f"{config.seed}:{seed['id']}:{idx}")
            return process_document(
                client=client,
                config=config,
                seed=seed,
                prompt_templates=prompt_templates,
                print_llm_io=print_llm_io,
                include_extra_fields=include_extra_fields,
                index=idx,
                total=total,
                rng=local_rng,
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
        logger.info("No pending per-doc work; using existing per_doc output")

    per_docs = load_jsonl_records(config.per_doc_output)
    # Preserve seed order for multidoc assembly.
    by_id = {r["id"]: r for r in per_docs if isinstance(r.get("id"), str)}
    ordered = [by_id[s["id"]] for s in seeds if s["id"] in by_id]
    logger.info(
        "Per-doc ready=%d / seeds=%d (new_ok=%d new_fail=%d)",
        len(ordered),
        len(seeds),
        successes,
        failures,
    )

    if not ordered:
        logger.error("No per-doc records available for multidoc assembly")
        return 1

    logger.info(
        "Stage 6: multidoc assemble K=%d N1=%d N2=%d N3=%d revisit_prob=%.2f",
        len(ordered),
        config.n1,
        config.n2,
        config.n3,
        config.revisit_prob,
    )
    conversation = assemble_multidoc_conversation(
        ordered,
        n1=config.n1,
        n2=config.n2,
        n3=config.n3,
        revisit_prob=config.revisit_prob,
        rng=rng,
    )
    conversation["model"] = config.model
    conversation["generated_at"] = datetime.now(timezone.utc).isoformat()
    conversation["full_summaries"] = {
        r["id"]: r.get("full_summary", "") for r in ordered
    }
    projected = project_record(
        conversation,
        MINIMUM_CONV_KEYS,
        EXTRA_CONV_KEYS,
        include_extra=include_extra_fields,
    )
    if config.conversations_output.exists():
        config.conversations_output.unlink()
    append_jsonl(config.conversations_output, projected)
    n_turns = len(conversation["conversations"])
    logger.info(
        "Wrote conversation id=%s turns=%d docs=%s -> %s",
        conversation["id"],
        n_turns,
        conversation["doc_ids"],
        config.conversations_output,
    )

    if failures and successes == 0 and pending:
        return 1
    if failures and successes:
        logger.warning("Partial failure: %d succeeded, %d failed", successes, failures)
        return 1
    # Also fail if every doc somehow lacks usable QAs after assembly of emptyish conversation.
    if n_turns < 2:
        logger.error("Conversation has too few turns")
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
        help="Include provenance fields (model, generated_at, counts, summaries) in outputs",
    )
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    config = bind_run_output_dir(config)
    file_log_path = setup_logging(config)
    logger.info("hierarchical_synth quick run starting")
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
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
