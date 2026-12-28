#!/usr/bin/env python3
"""CoSy: sample conversational graphs and synthesize grounded QA dialogs."""

from __future__ import annotations

import argparse
import logging
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.graph import graph_payload, sample_chain
from lib.io_utils import fill, load_jsonl, load_prompt, write_json, write_jsonl
from lib.parse import grounded, parse_turn, word_count
from common_lib.llm import make_client

logger = logging.getLogger(__name__)
STYLES = ("layman", "expert")
LINK_PROMPTS = {"L1": "l1_entity.txt", "L2": "l2_style.txt", "L3": "l3_coref.txt"}


def setup_logging(config) -> None:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(console)
    file_handler = logging.FileHandler(config.run_log, "w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(file_handler)


def chat(client, *, prompt, name, model, temperature, max_tokens, reasoning, print_llm_io) -> str:
    last = None
    for attempt in range(1, 4):
        if print_llm_io:
            logger.info("=== %s PROMPT BEGIN ===\n%s\n=== %s PROMPT END ===", name.upper(), prompt, name.upper())
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body={"reasoning": {"effort": "none"}},
                timeout=90,
            )
            raw = (resp.choices[0].message.content or "") if resp.choices else ""
        except Exception as exc:  # noqa: BLE001
            last = exc
            logger.warning("%s fail %d: %s", name, attempt, exc)
            continue
        if not isinstance(raw, str):
            raw = str(raw)
        if not raw.strip() and getattr(resp, "reasoning", None):
            raw = str(resp.reasoning)
        if print_llm_io:
            logger.info("=== %s RESPONSE BEGIN ===\n%s\n=== %s RESPONSE END ===", name.upper(), raw, name.upper())
        if raw.strip():
            return raw.strip()
        last = RuntimeError("empty response")
        logger.warning("%s empty response %d", name, attempt)
    raise RuntimeError(f"{name}: {last}")


def ask(client, config, prompt: str, name: str, print_llm_io: bool) -> str:
    return chat(
        client,
        prompt=prompt,
        name=name,
        model=config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        reasoning=config.reasoning,
        print_llm_io=print_llm_io,
    )


def history_text(turns: list[dict]) -> str:
    if not turns:
        return "(none)"
    lines = []
    for i, turn in enumerate(turns, 1):
        lines.append(f"Turn {i} user: {turn['question']}")
        lines.append(f"Turn {i} assistant: {turn['answer']}")
    return "\n".join(lines)


def prev_turn_text(turns: list[dict], context: str) -> str:
    if not turns:
        return context
    last = turns[-1]
    return f"user: {last['question']}\nassistant: {last['answer']}"


def filter_docs(docs: list[dict], min_chars: int) -> tuple[list[dict], list[dict]]:
    kept = []
    decisions = []
    for doc in docs:
        context = str(doc.get("context") or "").strip()
        keep = len(context) >= min_chars
        reason = "keep" if keep else "short_or_empty_context"
        decisions.append({"doc_id": doc.get("doc_id"), "keep": keep, "reason": reason, "chars": len(context)})
        logger.info("filter %s keep=%s reason=%s chars=%d", doc.get("doc_id"), keep, reason, len(context))
        if keep:
            kept.append({**doc, "context": context})
    return kept, decisions


def build_prompt(project_root: Path, link: str, context: str, turns: list[dict], style: str) -> str:
    template = load_prompt(project_root, LINK_PROMPTS[link])
    return fill(
        template,
        context=context,
        history=history_text(turns),
        style=style,
        prev_turn=prev_turn_text(turns, context),
    )


def synthesize_turn(client, config, link: str, context: str, turns: list[dict], style: str, print_llm_io: bool) -> dict:
    prompt = build_prompt(config.project_root, link, context, turns, style)
    last_raw = ""
    for attempt in range(1, 4):
        raw = ask(client, config, prompt, f"{link.lower()}_turn", print_llm_io)
        last_raw = raw
        parsed = parse_turn(raw)
        if parsed:
            return {**parsed, "raw": raw, "style": style, "link": link}
        logger.warning("%s parse failed attempt %d", link, attempt)
    raise RuntimeError(f"{link} could not parse turn: {last_raw[:200]}")


def curate_conversation(conv: dict, max_answer_words: int) -> tuple[bool, str]:
    if not conv.get("turns"):
        return False, "no_turns"
    for turn in conv["turns"]:
        if not turn.get("question") or not turn.get("answer"):
            return False, "empty_qa"
        if word_count(turn["answer"]) > max_answer_words:
            return False, "answer_too_long"
        if not grounded(turn["answer"], conv["context"]):
            return False, "ungrounded_answer"
    return True, "keep"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    bind_run_output_dir(config, run_dir)
    setup_logging(config)
    rng = random.Random(config.seed)
    client = make_client()
    now = datetime.now(timezone.utc).isoformat()

    logger.info("=== Stage 1: Load and filter documents ===")
    docs = load_jsonl(config.docs)
    write_jsonl(run_dir / "loaded_docs.jsonl", docs)
    kept, decisions = filter_docs(docs, config.min_context_chars)
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)
    write_jsonl(run_dir / "filtered_docs.jsonl", kept)
    logger.info("loaded=%d kept=%d dropped=%d", len(docs), len(kept), len(docs) - len(kept))
    if not kept:
        raise RuntimeError("no documents left after filtering")

    logger.info("=== Stage 2: Build conversational graph ===")
    graph = graph_payload()
    write_json(run_dir / "graph.json", graph)
    logger.info("vertices=%s edges=%d", graph["vertices"], len(graph["edges"]))

    logger.info("=== Stage 3: Sample conversational chains ===")
    chains = []
    for i in range(config.num_conversations):
        doc = kept[i % len(kept)]
        chain = sample_chain(config.conversation_length, rng)
        row = {
            "conversation_id": f"c{i+1}",
            "doc_id": doc["doc_id"],
            "chain": chain,
        }
        chains.append(row)
        logger.info("chain %s doc=%s links=%s", row["conversation_id"], row["doc_id"], chain)
    write_jsonl(run_dir / "chains.jsonl", chains)

    logger.info("=== Stage 4: Execute links into turns ===")
    docs_by_id = {doc["doc_id"]: doc for doc in kept}
    turns_raw = []
    conversations = []
    for chain_row in chains:
        doc = docs_by_id[chain_row["doc_id"]]
        turns = []
        for step, link in enumerate(chain_row["chain"], 1):
            style = rng.choice(STYLES)
            turn = synthesize_turn(client, config, link, doc["context"], turns, style, args.print_llm_io)
            record = {
                "conversation_id": chain_row["conversation_id"],
                "doc_id": doc["doc_id"],
                "step": step,
                **turn,
            }
            turns_raw.append(record)
            turns.append({k: record[k] for k in ("link", "style", "question", "answer", "cot")})
            logger.info(
                "turn %s step=%d link=%s q=%s",
                chain_row["conversation_id"],
                step,
                link,
                turn["question"][:80],
            )
        conversations.append(
            {
                "conversation_id": chain_row["conversation_id"],
                "doc_id": doc["doc_id"],
                "context": doc["context"],
                "chain": chain_row["chain"],
                "turns": turns,
                "model": config.model,
                "generated_at": now,
            }
        )
    write_jsonl(run_dir / "turns_raw.jsonl", turns_raw)
    write_jsonl(run_dir / "conversations_raw.jsonl", conversations)

    logger.info("=== Stage 5: Curate conversations ===")
    curation = []
    final = []
    for conv in conversations:
        keep, reason = curate_conversation(conv, config.max_answer_words)
        curation.append({"conversation_id": conv["conversation_id"], "keep": keep, "reason": reason})
        logger.info("curate %s keep=%s reason=%s", conv["conversation_id"], keep, reason)
        if keep:
            final.append(conv)
    write_jsonl(run_dir / "curation_decisions.jsonl", curation)
    write_jsonl(run_dir / "final.jsonl", final)

    summary = {
        "loaded_docs": len(docs),
        "filtered_docs": len(kept),
        "chains": len(chains),
        "raw_conversations": len(conversations),
        "final": len(final),
        "model": config.model,
        "conversation_length": config.conversation_length,
        "artifacts": [
            "loaded_docs.jsonl",
            "filter_decisions.jsonl",
            "filtered_docs.jsonl",
            "graph.json",
            "chains.jsonl",
            "turns_raw.jsonl",
            "conversations_raw.jsonl",
            "curation_decisions.jsonl",
            "final.jsonl",
        ],
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("done final=%d run_dir=%s", len(final), run_dir)
    if not final:
        raise RuntimeError("no conversations kept after curation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
