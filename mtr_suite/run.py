#!/usr/bin/env python3
"""MTR-Suite: conversational retrieval data curation + synthesis (minimal quick run)."""

from __future__ import annotations

import argparse
import copy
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

from lib.cluster import Cluster, ClusterDoc, greedy_traversal_cluster  # noqa: E402
from lib.config import MtrSuiteConfig, bind_run_output_dir, load_config  # noqa: E402
from lib.curate import Chunk, curate_corpus  # noqa: E402
from lib.expand import expand_dialogues_to_samples  # noqa: E402
from lib.generate import (  # noqa: E402
    build_query_prompt,
    build_response_prompt,
    parse_query_response,
    parse_response_text,
    preview_text,
)
from lib.humanize import accept_humanize_rewrite, build_humanize_prompt, humanize_preview  # noqa: E402
from lib.io_utils import load_corpus_jsonl, load_text_prompt, write_jsonl  # noqa: E402
from lib.quality import (  # noqa: E402
    build_quality_edu_prompt,
    parse_quality_edu_response,
    passes_quality_edu_thresholds,
)
from lib.topic_switch import apply_hard_topic_switch  # noqa: E402

logger = logging.getLogger(__name__)

LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
LOG_DATE_FORMAT = "%H:%M:%S"
FILE_LOG_LEVEL = "DEBUG"
DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_REASONING_EFFORTS = frozenset({"low", "medium", "high", "minimal", "none"})
EMBEDDING_BATCH_SIZE = 64

MINIMUM_DIALOGUE_KEYS = (
    "dialogue_id",
    "cluster_idx",
    "messages",
    "turns",
)
EXTRA_DIALOGUE_KEYS = ("model", "generated_at", "switch_turn", "ctxs", "cluster_idx_b")

MINIMUM_SAMPLE_KEYS = (
    "sample_id",
    "dialogue_id",
    "turn",
    "messages",
    "ground_truth_document_idx",
    "ground_truth_text",
    "ctxs",
)
EXTRA_SAMPLE_KEYS = ("model", "generated_at", "switch_turn")


def setup_logging(config: MtrSuiteConfig) -> Path:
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


def embed_documents(
    client: OpenAI,
    texts: list[str],
    *,
    model: str,
) -> list[list[float]]:
    """Batch-embed texts via OpenAI-compatible embeddings.create."""
    if not texts:
        return []
    if not model or not model.strip():
        raise ValueError("embedding model is required")
    vectors: list[list[float]] = []
    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[start : start + EMBEDDING_BATCH_SIZE]
        response = client.embeddings.create(model=model, input=batch)
        ordered = sorted(response.data, key=lambda item: item.index)
        vectors.extend(list(item.embedding) for item in ordered)
    return vectors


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
    config: MtrSuiteConfig,
    prompt: str,
    prompt_name: str,
    print_llm_io: bool,
    max_tokens: int | None = None,
    model: str | None = None,
    temperature: float | None = None,
) -> str:
    log_llm_io("PROMPT", prompt_name, prompt, enabled=print_llm_io)
    kwargs: dict[str, Any] = {
        "model": model if model is not None else config.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": config.temperature if temperature is None else temperature,
        "max_tokens": max_tokens if max_tokens is not None else config.max_tokens,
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


def filter_chunks_quality_edu(
    chunks: list[Chunk],
    *,
    config: MtrSuiteConfig,
    client: OpenAI,
    template: str,
    print_llm_io: bool,
) -> list[Chunk]:
    """Drop chunks that fail online NVIDIA / FineWeb-EDU stand-in thresholds."""
    kept: list[Chunk] = []
    for chunk in chunks:
        prompt = build_quality_edu_prompt(template, text=chunk.text)
        try:
            raw = chat(
                client,
                config=config,
                prompt=prompt,
                prompt_name=f"quality_edu_{chunk.chunk_id}",
                print_llm_io=print_llm_io,
                model=config.quality_model,
                temperature=0.0,
                max_tokens=config.quality_max_tokens,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Quality scoring failed for %s: %s (drop)",
                chunk.chunk_id,
                exc,
            )
            continue

        score = parse_quality_edu_response(raw)
        if score is None:
            logger.warning(
                "Quality scoring unparseable for %s: %r (drop)",
                chunk.chunk_id,
                preview_text(raw),
            )
            continue

        ok = passes_quality_edu_thresholds(
            score,
            min_quality=config.min_quality,
            min_edu_score=config.min_edu_score,
        )
        logger.info(
            "Quality %s quality=%s edu=%d keep=%s",
            chunk.chunk_id,
            score.quality,
            score.edu_score,
            ok,
        )
        if ok:
            kept.append(chunk)
    return kept


def _ctxs_payload(cluster: Cluster) -> list[dict[str, Any]]:
    return [
        {
            "document_idx": doc.document_idx,
            "chunk_id": doc.chunk_id,
            "source_id": doc.source_id,
            "text": doc.text,
        }
        for doc in cluster.ctxs
    ]


def _sample_docs(cluster: Cluster, *, k: int, rng: random.Random) -> list[ClusterDoc]:
    if k >= len(cluster.ctxs):
        return list(cluster.ctxs)
    return rng.sample(list(cluster.ctxs), k=k)


def generate_dialogue_for_cluster(
    cluster: Cluster,
    *,
    config: MtrSuiteConfig,
    client: OpenAI,
    templates: dict[str, str],
    rng: random.Random,
    print_llm_io: bool,
) -> dict[str, Any] | None:
    dialogue_id = f"cluster-{cluster.cluster_idx}"
    messages: list[dict[str, str]] = []
    turns: list[dict[str, Any]] = []
    now = datetime.now(timezone.utc).isoformat()

    for turn in range(1, config.num_turns + 1):
        selected = _sample_docs(cluster, k=config.docs_per_query, rng=rng)
        query_template = (
            templates["query_wo_history"] if turn == 1 else templates["query_w_history"]
        )
        query_prompt = build_query_prompt(
            query_template,
            documents=selected,
            messages=messages if turn > 1 else None,
        )
        logger.info(
            "[%s] turn=%d questioner docs=%s",
            dialogue_id,
            turn,
            [d.chunk_id for d in selected],
        )
        try:
            raw_query = chat(
                client,
                config=config,
                prompt=query_prompt,
                prompt_name=f"query_turn_{turn}",
                print_llm_io=print_llm_io,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("[%s] turn=%d questioner LLM error: %s", dialogue_id, turn, exc)
            return None

        parsed = parse_query_response(raw_query)
        if parsed is None:
            logger.error("[%s] turn=%d failed to parse query: %r", dialogue_id, turn, preview_text(raw_query))
            return None
        if parsed.local_doc_id < 1 or parsed.local_doc_id > len(selected):
            logger.error(
                "[%s] turn=%d doc tag %d out of range (1..%d)",
                dialogue_id,
                turn,
                parsed.local_doc_id,
                len(selected),
            )
            return None

        gold = selected[parsed.local_doc_id - 1]
        logger.info(
            "[%s] turn=%d query=%r gold=%s",
            dialogue_id,
            turn,
            preview_text(parsed.query),
            gold.chunk_id,
        )

        response_prompt = build_response_prompt(
            templates["response"],
            gold_doc=gold,
            question=parsed.query,
        )
        # Match upstream: include prior dialogue turns before the response prompt.
        history_prefix = ""
        if messages:
            history_lines = []
            for msg in messages:
                role = "User" if msg["role"] == "user" else "Assistant"
                history_lines.append(f"{role}: {msg['content']}")
            history_prefix = (
                "**Conversation History:**\n"
                + "\n".join(history_lines)
                + "\n\n"
            )
        full_response_prompt = history_prefix + response_prompt

        try:
            raw_response = chat(
                client,
                config=config,
                prompt=full_response_prompt,
                prompt_name=f"response_turn_{turn}",
                print_llm_io=print_llm_io,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("[%s] turn=%d responder LLM error: %s", dialogue_id, turn, exc)
            return None

        answer = parse_response_text(raw_response)
        if len(answer) < config.min_response_chars:
            logger.error(
                "[%s] turn=%d response too short (%d < %d)",
                dialogue_id,
                turn,
                len(answer),
                config.min_response_chars,
            )
            return None

        messages.append({"role": "user", "content": parsed.query})
        messages.append({"role": "assistant", "content": answer})
        turns.append(
            {
                "turn": turn,
                "query": parsed.query,
                "response": answer,
                "ground_truth_document_idx": gold.document_idx,
                "ground_truth_chunk_id": gold.chunk_id,
                "ground_truth_text": gold.text,
            }
        )
        logger.info("[%s] turn=%d response_preview=%r", dialogue_id, turn, preview_text(answer))

    return {
        "dialogue_id": dialogue_id,
        "cluster_idx": cluster.cluster_idx,
        "messages": messages,
        "turns": turns,
        "ctxs": _ctxs_payload(cluster),
        "switch_turn": -1,
        "model": config.model,
        "generated_at": now,
    }


def humanize_dialogue(
    dialogue: dict[str, Any],
    *,
    config: MtrSuiteConfig,
    client: OpenAI,
    template: str,
    print_llm_io: bool,
) -> dict[str, Any]:
    """Rewrite user queries for turns 2+ (Polisher)."""
    updated = copy.deepcopy(dialogue)
    messages = updated["messages"]
    num_turns = len(updated["turns"])
    for turn_idx in range(1, num_turns):  # skip first turn
        prompt = build_humanize_prompt(template, messages=messages, turn_idx=turn_idx)
        logger.info(
            "[%s] humanize turn=%d original=%r",
            updated["dialogue_id"],
            turn_idx + 1,
            preview_text(messages[turn_idx * 2]["content"]),
        )
        try:
            raw = chat(
                client,
                config=config,
                prompt=prompt,
                prompt_name=f"humanize_turn_{turn_idx + 1}",
                print_llm_io=print_llm_io,
                max_tokens=config.humanize_max_tokens,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("[%s] humanize LLM error: %s (keep original)", updated["dialogue_id"], exc)
            continue

        original = messages[turn_idx * 2]["content"]
        rewrite = accept_humanize_rewrite(original=original, rewrite=raw)
        logger.info(
            "[%s] humanize turn=%d %s",
            updated["dialogue_id"],
            turn_idx + 1,
            humanize_preview(original, rewrite),
        )
        if rewrite is None:
            continue
        messages[turn_idx * 2]["content"] = rewrite
        updated["turns"][turn_idx]["query"] = rewrite
    return updated


def run_pipeline(
    config: MtrSuiteConfig,
    *,
    include_extra_fields: bool,
    print_llm_io: bool,
) -> int:
    config = bind_run_output_dir(config)
    file_log_path = setup_logging(config)
    logger.info("Run log file: %s", file_log_path)
    logger.info("Output dir: %s", config.output_dir)

    if config.random_seed is None:
        resolved_seed = random.SystemRandom().randint(0, 2**31 - 1)
        logger.info("RNG seed (auto-generated): %d", resolved_seed)
    else:
        resolved_seed = config.random_seed
        logger.info("RNG seed: %d", resolved_seed)
    rng = random.Random(resolved_seed)

    logger.info("=== Stage 1: load corpus ===")
    docs = load_corpus_jsonl(config.corpus)
    logger.info("Loaded %d corpus documents from %s", len(docs), config.corpus)

    logger.info(
        "=== Stage 2: curate (strip / chunk / dedup=%s / length) ===",
        config.dedup_method,
    )
    chunks = curate_corpus(
        docs,
        chunk_size=config.chunk_size,
        min_chunk_chars=config.min_chunk_chars,
        dedup_jaccard_threshold=config.dedup_jaccard_threshold,
        dedup_method=config.dedup_method,
        minhash_num_perm=config.minhash_num_perm,
    )
    logger.info("Curated chunks after length/dedup: %d", len(chunks))

    templates = {
        "query_wo_history": load_text_prompt(config.prompt_query_wo_history_path),
        "query_w_history": load_text_prompt(config.prompt_query_w_history_path),
        "response": load_text_prompt(config.prompt_response_path),
        "humanize": load_text_prompt(config.prompt_humanize_path),
        "quality_edu": load_text_prompt(config.prompt_quality_edu_path),
    }
    client = make_client()

    logger.info(
        "=== Stage 2b: online quality + edu filter (min_quality=%s min_edu=%d) ===",
        config.min_quality,
        config.min_edu_score,
    )
    before_quality = len(chunks)
    chunks = filter_chunks_quality_edu(
        chunks,
        config=config,
        client=client,
        template=templates["quality_edu"],
        print_llm_io=print_llm_io,
    )
    logger.info(
        "Chunks after quality/edu filter: %d (dropped %d)",
        len(chunks),
        before_quality - len(chunks),
    )
    if len(chunks) < config.cluster_size:
        logger.error(
            "Not enough chunks (%d) for cluster_size=%d",
            len(chunks),
            config.cluster_size,
        )
        return 1

    logger.info("=== Stage 3: embed + greedy traversal clustering ===")
    logger.info(
        "Embedding %d chunks with model=%s",
        len(chunks),
        config.embedding_model,
    )
    try:
        embeddings = embed_documents(
            client,
            [chunk.text for chunk in chunks],
            model=config.embedding_model,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("Chunk embedding failed: %s", exc)
        return 1
    logger.info(
        "Got %d embeddings (dim=%d)",
        len(embeddings),
        len(embeddings[0]) if embeddings else 0,
    )

    clusters = greedy_traversal_cluster(
        chunks,
        embeddings,
        cluster_size=config.cluster_size,
        max_clusters=config.max_clusters,
    )
    logger.info("Clusters built: %d (size=%d)", len(clusters), config.cluster_size)
    for cluster in clusters:
        logger.info(
            "Cluster %d: %s",
            cluster.cluster_idx,
            [doc.chunk_id for doc in cluster.ctxs],
        )
    if not clusters:
        logger.error("No complete clusters produced")
        return 1

    logger.info("=== Stage 4: multi-turn Questioner + Responder ===")
    dialogues: list[dict[str, Any]] = []
    failures = 0
    for cluster in clusters:
        dialogue = generate_dialogue_for_cluster(
            cluster,
            config=config,
            client=client,
            templates=templates,
            rng=rng,
            print_llm_io=print_llm_io,
        )
        if dialogue is None:
            failures += 1
            continue
        dialogues.append(dialogue)

    if not dialogues:
        logger.error("All dialogue generations failed")
        return 1

    logger.info("=== Stage 5: Polisher (humanize turn 2+) ===")
    polished: list[dict[str, Any]] = []
    for dialogue in dialogues:
        if config.num_turns < 2:
            polished.append(dialogue)
            continue
        polished.append(
            humanize_dialogue(
                dialogue,
                config=config,
                client=client,
                template=templates["humanize"],
                print_llm_io=print_llm_io,
            )
        )

    logger.info("=== Stage 6: hard topic switch ===")
    switched = apply_hard_topic_switch(
        polished,
        switch_ratio=config.switch_ratio,
        num_turns=config.num_turns,
        rng=rng,
    )
    logger.info("Dialogues after switch stage: %d", len(switched))

    logger.info("=== Stage 7: expand + write ===")
    samples = expand_dialogues_to_samples(switched)
    dialogue_rows = [
        project_record(
            row,
            MINIMUM_DIALOGUE_KEYS,
            EXTRA_DIALOGUE_KEYS,
            include_extra=include_extra_fields,
        )
        for row in switched
    ]
    sample_rows = [
        project_record(
            row,
            MINIMUM_SAMPLE_KEYS,
            EXTRA_SAMPLE_KEYS,
            include_extra=include_extra_fields,
        )
        for row in samples
    ]
    write_jsonl(config.dialogues_output, dialogue_rows)
    write_jsonl(config.samples_output, sample_rows)
    logger.info(
        "Wrote %d dialogues -> %s",
        len(dialogue_rows),
        config.dialogues_output,
    )
    logger.info(
        "Wrote %d samples -> %s",
        len(sample_rows),
        config.samples_output,
    )

    if failures > 0:
        logger.warning("Completed with %d cluster generation failure(s)", failures)
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config file")
    parser.add_argument(
        "--include-extra-fields",
        action="store_true",
        help="Include model, generated_at, ctxs, switch_turn in output JSONL",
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
