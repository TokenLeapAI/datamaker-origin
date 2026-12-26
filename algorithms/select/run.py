#!/usr/bin/env python3
"""SELECT: deletion-only refinement, alignment, BIO labeling, token deletion."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.align import classify_alignment, find_longest_match_segments, kept_char_spans
from lib.bio import assign_bio, reconstruct, viterbi
from lib.config import bind_run_output_dir, load_config
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.parse import parse_refinement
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
        return raw
    raise RuntimeError(f"{name}: {last}")


def preview(text: str, n: int = 80) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 3] + "..."


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    config = bind_run_output_dir(config, run_dir)
    setup_logging(config)
    client = make_client()
    now = datetime.now(timezone.utc).isoformat()
    prompt_tmpl = load_text_prompt(config.project_root, "refine")

    logger.info("=== Stage 1: Load ===")
    docs = load_jsonl(config.documents)
    write_jsonl(run_dir / "loaded.jsonl", docs)
    logger.info("loaded %d documents", len(docs))

    logger.info("=== Stage 2: Deletion-only refinement ===")
    refined_rows = []
    dropped_refine = []
    for doc in docs:
        prompt = fill(prompt_tmpl, input_text=doc["text"])
        raw = chat(
            client,
            prompt=prompt,
            name=f"refine:{doc['id']}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        reason, refined = parse_refinement(raw)
        row = {
            "id": doc["id"],
            "url": doc.get("url"),
            "text": doc["text"],
            "refinement_reason": reason,
            "refined_text": refined,
            "raw_response": raw,
        }
        if not refined:
            dropped_refine.append({**row, "drop_reason": "empty_or_low_quality"})
            logger.info("drop %s: empty refined_text", doc["id"])
            continue
        refined_rows.append(row)
        logger.info("refined %s -> %s", doc["id"], preview(refined))
    write_jsonl(run_dir / "refined_raw.jsonl", refined_rows)
    write_jsonl(run_dir / "refined_dropped.jsonl", dropped_refine)
    logger.info("kept %d / dropped %d after refinement", len(refined_rows), len(dropped_refine))

    logger.info("=== Stage 3: Alignment and verification ===")
    alignment_rows = []
    aligned_rows = []
    unaligned_rows = []
    for row in refined_rows:
        matches = find_longest_match_segments(row["text"], row["refined_text"], config.l_min)
        case, adjusted, adj_matches = classify_alignment(
            row["text"], row["refined_text"], matches, config.delta_max
        )
        rec = {
            **row,
            "matches": [list(m) for m in matches],
            "alignment_case": case,
            "adjusted_text": adjusted,
            "adjusted_matches": [list(m) for m in adj_matches],
        }
        alignment_rows.append(rec)
        if case == "unaligned":
            unaligned_rows.append(rec)
            logger.info("unaligned %s matches=%d", row["id"], len(matches))
        else:
            aligned_rows.append(rec)
            logger.info("%s %s matches=%d", case, row["id"], len(adj_matches))
    write_jsonl(run_dir / "alignment.jsonl", alignment_rows)
    write_jsonl(run_dir / "aligned.jsonl", aligned_rows)
    write_jsonl(run_dir / "unaligned.jsonl", unaligned_rows)
    logger.info("aligned/adjusted %d; unaligned %d", len(aligned_rows), len(unaligned_rows))

    logger.info("=== Stage 4: BIO labeling ===")
    labeled = []
    for row in aligned_rows:
        spans = kept_char_spans([tuple(m) for m in row["adjusted_matches"]])
        tokens, labels = assign_bio(row["text"], spans)
        rec = {**row, "tokens": tokens, "labels": labels, "kept_spans": [list(s) for s in spans]}
        labeled.append(rec)
        logger.info("labeled %s tokens=%d keep=%d", row["id"], len(tokens), sum(1 for x in labels if x != "O"))
    write_jsonl(run_dir / "bio_labels.jsonl", labeled)

    logger.info("=== Stage 5: Viterbi decode and token deletion ===")
    decoded = []
    final_rows = []
    for row in labeled:
        path = viterbi(row["labels"])
        curated = reconstruct(row["text"], row["tokens"], path)
        rec = {**row, "viterbi_labels": path, "curated_text": curated}
        decoded.append(rec)
        if not curated.strip():
            logger.info("drop %s: empty after Viterbi deletion", row["id"])
            continue
        final_rows.append(
            {
                "id": row["id"],
                "url": row.get("url"),
                "text": curated,
                "tokens": row["tokens"],
                "labels": path,
                "alignment_case": row["alignment_case"],
                "model": config.model,
                "generated_at": now,
            }
        )
        logger.info("curated %s -> %s", row["id"], preview(curated))
    write_jsonl(run_dir / "viterbi.jsonl", decoded)
    write_jsonl(run_dir / "final.jsonl", final_rows)

    summary = {
        "loaded": len(docs),
        "refined": len(refined_rows),
        "dropped_refine": len(dropped_refine),
        "aligned": len(aligned_rows),
        "unaligned": len(unaligned_rows),
        "final": len(final_rows),
        "l_min": config.l_min,
        "delta_max": config.delta_max,
        "model": config.model,
        "artifacts": [
            "loaded.jsonl",
            "refined_raw.jsonl",
            "refined_dropped.jsonl",
            "alignment.jsonl",
            "aligned.jsonl",
            "unaligned.jsonl",
            "bio_labels.jsonl",
            "viterbi.jsonl",
            "final.jsonl",
        ],
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("done final=%d run_dir=%s", len(final_rows), run_dir)
    return 0 if final_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
