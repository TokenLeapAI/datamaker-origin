#!/usr/bin/env python3
"""CQF pitfalls: Wikipedia-style rephrase, educational scoring, filter reversals."""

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
from lib.curate import keyword_domain, strip_formatting, token_delta_ratio, word_count
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.parse import clean_rephrase, parse_educational_score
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


def score_text(client, config, prompt_tmpl, text, name, print_llm_io) -> tuple[int | None, str]:
    extract = (text or "")[: config.score_chars]
    prompt = prompt_tmpl.replace("{extract}", extract)
    raw = chat(
        client,
        prompt=prompt,
        name=name,
        model=config.model,
        temperature=config.temperature,
        max_tokens=min(config.max_tokens, 512),
        reasoning=config.reasoning,
        print_llm_io=print_llm_io,
    )
    return parse_educational_score(raw), raw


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
    rephrase_tmpl = load_text_prompt(config.project_root, "rephrase")
    score_tmpl = load_text_prompt(config.project_root, "score")

    logger.info("=== Stage 1: Load and length filter ===")
    docs = load_jsonl(config.documents)
    write_jsonl(run_dir / "loaded.jsonl", docs)
    kept, dropped = [], []
    for doc in docs:
        n = word_count(doc["text"])
        if n >= config.max_words:
            dropped.append({**doc, "word_count": n, "drop_reason": "too_long"})
            logger.info("drop %s words=%d", doc["id"], n)
        else:
            kept.append({**doc, "word_count": n, "domain": keyword_domain(doc["text"])})
    write_jsonl(run_dir / "length_dropped.jsonl", dropped)
    logger.info("loaded %d kept %d dropped %d", len(docs), len(kept), len(dropped))

    logger.info("=== Stage 2: Wikipedia-style rephrase ===")
    rephrased = []
    for doc in kept:
        prompt = fill(rephrase_tmpl, web_page=doc["text"])
        raw = chat(
            client,
            prompt=prompt,
            name=f"rephrase:{doc['id']}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        wiki = clean_rephrase(raw)
        ratio = token_delta_ratio(doc["text"], wiki)
        if ratio > config.token_margin:
            retry_prompt = prompt + "\n\nRevise the rewrite so its token count stays within 10% of the original."
            raw_retry = chat(
                client,
                prompt=retry_prompt,
                name=f"rephrase-retry:{doc['id']}",
                model=config.model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            wiki_retry = clean_rephrase(raw_retry)
            if token_delta_ratio(doc["text"], wiki_retry) < ratio:
                wiki, raw = wiki_retry, raw_retry
                logger.info("retry improved margin for %s", doc["id"])
        rec = {**doc, "wiki_text": wiki, "rephrase_raw": raw}
        rephrased.append(rec)
        logger.info("rephrased %s -> %s", doc["id"], preview(wiki))
    write_jsonl(run_dir / "rephrased.jsonl", rephrased)

    logger.info("=== Stage 3: Token margin and formatting strip ===")
    margin_rows = []
    stripped = []
    for row in rephrased:
        ratio = token_delta_ratio(row["text"], row["wiki_text"])
        rec = {**row, "token_delta_ratio": ratio, "within_margin": ratio <= config.token_margin}
        margin_rows.append(rec)
        no_fmt = strip_formatting(row["wiki_text"])
        stripped.append({**rec, "wiki_text_no_formatting": no_fmt})
        logger.info("margin %s ratio=%.3f within=%s", row["id"], ratio, rec["within_margin"])
    write_jsonl(run_dir / "margin.jsonl", margin_rows)
    write_jsonl(run_dir / "stripped.jsonl", stripped)

    logger.info("=== Stage 4: Educational CQF scoring ===")
    scored = []
    for row in stripped:
        raw_score, raw_resp = score_text(client, config, score_tmpl, row["text"], f"score-raw:{row['id']}", args.print_llm_io)
        wiki_score, wiki_resp = score_text(client, config, score_tmpl, row["wiki_text"], f"score-wiki:{row['id']}", args.print_llm_io)
        nofmt_score, nofmt_resp = score_text(
            client, config, score_tmpl, row["wiki_text_no_formatting"], f"score-nofmt:{row['id']}", args.print_llm_io
        )
        rec = {
            **row,
            "raw_score": raw_score,
            "wiki_score": wiki_score,
            "wiki_no_fmt_score": nofmt_score,
            "raw_score_int": None if raw_score is None else int(round(max(0, min(raw_score, 5)))),
            "wiki_score_int": None if wiki_score is None else int(round(max(0, min(wiki_score, 5)))),
            "score_raw_response": raw_resp,
            "score_wiki_response": wiki_resp,
            "score_nofmt_response": nofmt_resp,
        }
        scored.append(rec)
        logger.info("scores %s raw=%s wiki=%s nofmt=%s", row["id"], raw_score, wiki_score, nofmt_score)
    write_jsonl(run_dir / "scores.jsonl", scored)

    logger.info("=== Stage 5: Threshold filter and reversal audit ===")
    final_rows = []
    for row in scored:
        raw_s = row["raw_score"] if row["raw_score"] is not None else -1
        wiki_s = row["wiki_score"] if row["wiki_score"] is not None else -1
        rec = {
            "id": row["id"],
            "url": row.get("url"),
            "text": row["text"],
            "wiki_text": row["wiki_text"],
            "wiki_text_no_formatting": row["wiki_text_no_formatting"],
            "domain": row["domain"],
            "raw_score": row["raw_score"],
            "wiki_score": row["wiki_score"],
            "wiki_no_fmt_score": row["wiki_no_fmt_score"],
            "token_delta_ratio": row["token_delta_ratio"],
            "within_margin": row["within_margin"],
            "keep_raw_t3": raw_s >= config.threshold_low,
            "keep_wiki_t3": wiki_s >= config.threshold_low,
            "keep_raw_t4": raw_s >= config.threshold_high,
            "keep_wiki_t4": wiki_s >= config.threshold_high,
            "reversal_t3": raw_s < config.threshold_low <= wiki_s,
            "reversal_t4": raw_s < config.threshold_high <= wiki_s,
            "model": config.model,
            "generated_at": now,
        }
        final_rows.append(rec)
        logger.info(
            "audit %s raw=%s wiki=%s reversal_t3=%s",
            row["id"],
            row["raw_score"],
            row["wiki_score"],
            rec["reversal_t3"],
        )
    write_jsonl(run_dir / "final.jsonl", final_rows)
    summary = {
        "loaded": len(docs),
        "length_kept": len(kept),
        "length_dropped": len(dropped),
        "rephrased": len(rephrased),
        "final": len(final_rows),
        "reversals_t3": sum(1 for r in final_rows if r["reversal_t3"]),
        "model": config.model,
        "artifacts": [
            "loaded.jsonl",
            "length_dropped.jsonl",
            "rephrased.jsonl",
            "margin.jsonl",
            "stripped.jsonl",
            "scores.jsonl",
            "final.jsonl",
        ],
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("done final=%d run_dir=%s", len(final_rows), run_dir)
    return 0 if final_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
