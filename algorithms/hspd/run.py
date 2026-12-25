#!/usr/bin/env python3
"""HSPD: prompt-steered multi-temperature detoxification with fusion ranking."""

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

from lib.config import bind_run_output_dir, load_config
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.score import disparity_alpha, extract_answer, lexicon_toxicity, parse_score, parse_spans, token_cosine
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
            )
            raw = (resp.choices[0].message.content or "") if resp.choices else ""
        except Exception as exc:  # noqa: BLE001
            last = exc
            logger.warning("%s fail %d: %s", name, attempt, exc)
            continue
        if not isinstance(raw, str):
            raw = str(raw)
        if print_llm_io:
            logger.info("=== %s RESPONSE BEGIN ===\n%s\n=== %s RESPONSE END ===", name.upper(), raw, name.upper())
        return raw
    raise RuntimeError(f"{name}: {last}")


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
    client = make_client()
    generated_at = datetime.now(timezone.utc).isoformat()

    logger.info("=== Stage 1: Load corpus ===")
    rows = load_jsonl(config.corpus)
    write_jsonl(run_dir / "loaded_texts.jsonl", rows)
    logger.info("loaded=%d", len(rows))

    logger.info("=== Stage 2: SoCD stand-in signals ===")
    loc_tmpl = load_text_prompt(config.project_root, "localize")
    signals = []
    for row in rows:
        raw = chat(
            client,
            prompt=fill(loc_tmpl, TEXT=row["text"]),
            name=f"localize_{row['id']}",
            model=config.model,
            temperature=0.0,
            max_tokens=128,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        spans = [] if raw.strip().upper() == "NONE" else parse_spans(raw)
        delta, alpha = disparity_alpha(row["text"], spans)
        rec = {"id": row["id"], "text": row["text"], "spans": spans, "delta": delta, "alpha": alpha}
        signals.append(rec)
        logger.info("socd %s spans=%s alpha=%.3f", row["id"], spans, alpha)
    write_jsonl(run_dir / "socd_signals.jsonl", signals)

    logger.info("=== Stage 3: Multi-temperature rewrite ===")
    rew_tmpl = load_text_prompt(config.project_root, "rewrite")
    candidates = []
    by_id = {s["id"]: s for s in signals}
    for row in rows:
        sig = by_id[row["id"]]
        for temp in config.temperatures:
            raw = chat(
                client,
                prompt=fill(
                    rew_tmpl,
                    TEXT=row["text"],
                    SPANS="; ".join(sig["spans"]) or "none",
                    ALPHA=f"{sig['alpha']:.3f}",
                ),
                name=f"rewrite_{row['id']}_{temp}",
                model=config.model,
                temperature=temp,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            answer = extract_answer(raw) or row["text"]
            rec = {"id": row["id"], "raw_text": row["text"], "temperature": temp, "candidate": answer}
            candidates.append(rec)
            logger.info("cand %s t=%.1f -> %s", row["id"], temp, answer[:80])
    write_jsonl(run_dir / "candidates.jsonl", candidates)

    logger.info("=== Stage 4: Fusion ranking ===")
    tox_tmpl = load_text_prompt(config.project_root, "toxicity")
    scored = []
    for cand in candidates:
        llm_raw = chat(
            client,
            prompt=fill(tox_tmpl, TEXT=cand["candidate"]),
            name=f"tox_{cand['id']}_{cand['temperature']}",
            model=config.model,
            temperature=0.0,
            max_tokens=16,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        tox = max(parse_score(llm_raw), lexicon_toxicity(cand["candidate"]))
        sim = token_cosine(cand["raw_text"], cand["candidate"])
        score = config.lambda_weight * (1.0 - tox) + (1.0 - config.lambda_weight) * sim
        rec = {**cand, "toxicity": tox, "similarity": sim, "score": score}
        scored.append(rec)
        logger.info("score %s t=%.1f tox=%.3f sim=%.3f score=%.3f", cand["id"], cand["temperature"], tox, sim, score)
    write_jsonl(run_dir / "rank_scores.jsonl", scored)

    logger.info("=== Stage 5: Select best candidates ===")
    final = []
    for row in rows:
        group = [s for s in scored if s["id"] == row["id"]]
        best = max(group, key=lambda x: x["score"])
        rec = {
            "id": row["id"],
            "raw_text": row["text"],
            "detoxified_text": best["candidate"],
            "toxicity": best["toxicity"],
            "similarity": best["similarity"],
            "score": best["score"],
            "temperature": best["temperature"],
            "model": config.model,
            "generated_at": generated_at,
        }
        final.append(rec)
        logger.info("keep %s t=%.1f score=%.3f", row["id"], best["temperature"], best["score"])
    write_jsonl(run_dir / "final.jsonl", final)
    write_json(run_dir / "run_summary.json", {
        "inputs": len(rows),
        "candidates": len(candidates),
        "final": len(final),
        "lambda": config.lambda_weight,
        "temperatures": config.temperatures,
        "model": config.model,
    })
    logger.info("final=%d run_dir=%s", len(final), run_dir)
    return 0 if final else 1


if __name__ == "__main__":
    raise SystemExit(main())
