#!/usr/bin/env python3
"""Untie the Knots: curate documents and emit knotted long-context sequences."""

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
from lib.curate import heuristic_drop_reason, parse_quality, redact_pii, tokenize
from lib.io_utils import fill, load_jsonl, load_prompt, write_json, write_jsonl
from lib.utk import apply_utk, loss_mask
from common_lib.llm import make_client

logger = logging.getLogger(__name__)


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


def chat(client, prompt, model, temperature, max_tokens, reasoning, print_llm_io, name):
    last = None
    for attempt in range(3):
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
            print(f"=== LLM {name} prompt ===\n{prompt}\n=== LLM {name} response ===\n{raw}\n")
            logger.debug("LLM %s prompt:\n%s", name, prompt)
            logger.debug("LLM %s response:\n%s", name, raw)
        return raw
    raise RuntimeError(f"{name} failed: {last}")


def pack_sequences(docs: list[dict], seq_len: int, num_sequences: int, rng: random.Random) -> list[dict]:
    pool = list(docs)
    sequences = []
    for seq_idx in range(num_sequences):
        rng.shuffle(pool)
        packed_docs = []
        tokens: list[str] = []
        for doc in pool:
            packed_docs.append(doc)
            tokens.extend(doc["tokens"])
            tokens.append("<EOS>")
            if len(tokens) >= seq_len:
                break
        if not packed_docs:
            break
        sequences.append(
            {
                "seq_id": f"seq{seq_idx + 1}",
                "doc_ids": [doc["doc_id"] for doc in packed_docs],
                "docs": packed_docs,
                "tokens": tokens[: max(seq_len, len(tokens))],
            }
        )
    return sequences


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    stamp = datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S")
    run_dir = config.output_dir / stamp
    bind_run_output_dir(config, run_dir)
    setup_logging(config)
    rng = random.Random(config.seed)
    client = make_client()
    quality_prompt = load_prompt(config.project_root, "quality.txt")

    logger.info("=== Stage 1: Load documents ===")
    docs = load_jsonl(config.docs)
    write_jsonl(run_dir / "loaded_docs.jsonl", docs)
    logger.info("loaded=%d", len(docs))

    logger.info("=== Stage 2: Curate documents ===")
    decisions = []
    curated = []
    for doc in docs:
        reason = heuristic_drop_reason(doc)
        text = str(doc.get("text") or "")
        pii_count = 0
        if reason is None:
            text, pii_count = redact_pii(text)
            if not text.strip():
                reason = "empty_after_pii"
        quality = None
        if reason is None:
            prompt = fill(quality_prompt, text=text)
            raw = chat(
                client,
                prompt,
                config.model,
                config.temperature,
                config.max_tokens,
                config.reasoning,
                args.print_llm_io,
                f"quality:{doc.get('doc_id')}",
            )
            quality = parse_quality(raw)
            if quality is None:
                reason = "quality_parse_fail"
            elif quality["score"] < config.min_quality or not quality["keep"]:
                reason = "low_quality"
        keep = reason is None
        row = {
            "doc_id": doc.get("doc_id"),
            "keep": keep,
            "reason": reason or "keep",
            "pii_redacted": pii_count,
            "quality": quality,
        }
        decisions.append(row)
        logger.info(
            "curate %s keep=%s reason=%s pii=%d quality=%s",
            doc.get("doc_id"),
            keep,
            row["reason"],
            pii_count,
            None if quality is None else quality.get("score"),
        )
        if keep:
            curated.append(
                {
                    "doc_id": doc.get("doc_id"),
                    "source": doc.get("source"),
                    "domain": doc.get("domain"),
                    "text": text,
                }
            )
    write_jsonl(run_dir / "curation_decisions.jsonl", decisions)
    write_jsonl(run_dir / "curated_docs.jsonl", curated)
    logger.info("curated=%d dropped=%d", len(curated), len(docs) - len(curated))

    logger.info("=== Stage 3: Tokenize ===")
    tokenized = []
    for doc in curated:
        tokens = tokenize(doc["text"])
        tokenized.append({**doc, "tokens": tokens, "n_tokens": len(tokens)})
        logger.info("tokenize %s n_tokens=%d", doc["doc_id"], len(tokens))
    write_jsonl(run_dir / "tokenized_docs.jsonl", tokenized)

    logger.info("=== Stage 4: Pack sequences ===")
    packed = pack_sequences(tokenized, config.seq_len, config.num_sequences, rng)
    write_jsonl(
        run_dir / "packed_sequences.jsonl",
        [
            {
                "seq_id": item["seq_id"],
                "doc_ids": item["doc_ids"],
                "n_tokens": len(item["tokens"]),
                "tokens": item["tokens"],
            }
            for item in packed
        ],
    )
    logger.info("packed=%d", len(packed))

    logger.info("=== Stage 5: Apply UtK ===")
    augmented = []
    for item in packed:
        apply = rng.random() < config.utk_prob
        if apply:
            result = apply_utk(
                item["docs"],
                config.min_split_len,
                config.max_hops,
                rng,
                config.preserve_order,
            )
            tokens = result["tokens"]
            chunks = result["chunks"]
            parts = result["parts"]
        else:
            tokens = list(item["tokens"])
            chunks = []
            parts = []
        row = {
            "seq_id": item["seq_id"],
            "augmented": apply,
            "doc_ids": item["doc_ids"],
            "tokens": tokens,
            "text": " ".join(tokens),
            "chunks": chunks,
            "parts": parts,
        }
        augmented.append(row)
        preview = " ".join(tokens[:24])
        logger.info("utk %s augmented=%s n_tokens=%d preview=%s", item["seq_id"], apply, len(tokens), preview)
    write_jsonl(run_dir / "utk_sequences.jsonl", augmented)

    logger.info("=== Stage 6: Loss masks and final ===")
    final = []
    for item in augmented:
        tokens = item["tokens"]
        if not tokens:
            logger.info("drop empty %s", item["seq_id"])
            continue
        final.append(
            {
                "seq_id": item["seq_id"],
                "augmented": item["augmented"],
                "doc_ids": item["doc_ids"],
                "tokens": tokens,
                "text": item["text"],
                "loss_mask": loss_mask(tokens),
                "chunks": item["chunks"],
                "model": config.model,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            }
        )
    write_jsonl(run_dir / "final.jsonl", final)
    write_json(
        run_dir / "run_summary.json",
        {
            "loaded": len(docs),
            "curated": len(curated),
            "tokenized": len(tokenized),
            "packed": len(packed),
            "final": len(final),
            "seq_len": config.seq_len,
            "utk_prob": config.utk_prob,
            "max_hops": config.max_hops,
            "artifacts": [
                "loaded_docs.jsonl",
                "curation_decisions.jsonl",
                "curated_docs.jsonl",
                "tokenized_docs.jsonl",
                "packed_sequences.jsonl",
                "utk_sequences.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final), run_dir)


if __name__ == "__main__":
    main()
