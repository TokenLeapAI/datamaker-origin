#!/usr/bin/env python3
"""WikiOFGraph: collect sentences, extract graphs, filter with Data-QuestEval stand-in."""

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

from lib.collect import first_sentence, remove_parentheses, starts_excluded
from lib.config import bind_run_output_dir, load_config
from lib.io_utils import fill, load_jsonl, load_prompt, write_json, write_jsonl
from lib.parse import linearize, parse_triplets
from lib.questeval import mean, token_f1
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


def collect_sentences(articles: list[dict], min_chars: int, max_chars: int) -> tuple[list[dict], list[dict], list[dict]]:
    raw_rows = []
    decisions = []
    kept = []
    for article in articles:
        sentence = first_sentence(str(article.get("text") or ""))
        cleaned = remove_parentheses(sentence)
        reason = "keep"
        if not (min_chars <= len(sentence) <= max_chars):
            reason = "length"
        elif starts_excluded(sentence) or starts_excluded(cleaned):
            reason = "excluded_start"
        elif not cleaned:
            reason = "empty_after_clean"
        row = {
            "article_id": article.get("article_id"),
            "title": article.get("title"),
            "first_sentence": sentence,
            "text": cleaned,
        }
        raw_rows.append(row)
        keep = reason == "keep"
        decisions.append({**row, "keep": keep, "reason": reason, "chars": len(sentence)})
        logger.info("collect %s keep=%s reason=%s text=%s", row["article_id"], keep, reason, cleaned[:80])
        if keep:
            kept.append(row)
    return raw_rows, decisions, kept


def score_graph(client, config, text: str, triplets: list[dict], print_llm_io: bool) -> dict:
    qg = load_prompt(config.project_root, "generate_question.txt")
    qa = load_prompt(config.project_root, "answer_question.txt")
    selected = triplets[: config.max_questions]
    items = []
    scores = []
    for triplet in selected:
        question = ask(
            client,
            config,
            fill(
                qg,
                triplet=triplet["triplet"],
                subject=triplet["subject"],
                predicate=triplet["predicate"],
                object=triplet["object"],
            ),
            "questeval_qg",
            print_llm_io,
        )
        answer = ask(
            client,
            config,
            fill(qa, text=text, question=question),
            "questeval_qa",
            print_llm_io,
        )
        score = token_f1(answer, triplet["object"])
        scores.append(score)
        items.append(
            {
                "triplet": triplet["triplet"],
                "question": question,
                "answer": answer,
                "gold": triplet["object"],
                "f1": score,
            }
        )
        logger.info("questeval q=%s a=%s gold=%s f1=%.3f", question[:80], answer[:80], triplet["object"][:80], score)
    return {"items": items, "score": mean(scores)}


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
    now = datetime.now(timezone.utc).isoformat()

    logger.info("=== Stage 1: Collect source sentences ===")
    articles = load_jsonl(config.articles)
    write_jsonl(run_dir / "loaded_articles.jsonl", articles)
    raw_rows, decisions, kept = collect_sentences(articles, config.min_chars, config.max_chars)
    write_jsonl(run_dir / "sentences_raw.jsonl", raw_rows)
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)
    write_jsonl(run_dir / "source_sentences.jsonl", kept)
    logger.info("loaded=%d kept=%d dropped=%d", len(articles), len(kept), len(articles) - len(kept))
    if not kept:
        raise RuntimeError("no source sentences kept")

    logger.info("=== Stage 2: Extract graphs ===")
    extract_prompt = load_prompt(config.project_root, "extract_graph.txt")
    graphs_raw = []
    graphs = []
    for row in kept:
        raw = ask(client, config, fill(extract_prompt, text=row["text"]), "extract_graph", args.print_llm_io)
        triplets = parse_triplets(raw)
        graphs_raw.append({**row, "raw": raw})
        parsed = {**row, "triplets": triplets, "triplet": linearize(triplets)}
        graphs.append(parsed)
        logger.info("extract %s triplets=%d preview=%s", row["article_id"], len(triplets), parsed["triplet"][:120])
    write_jsonl(run_dir / "graphs_raw.jsonl", graphs_raw)
    write_jsonl(run_dir / "graphs.jsonl", graphs)

    logger.info("=== Stage 3: Data-QuestEval filtering ===")
    scores = []
    final = []
    for graph in graphs:
        if not graph["triplets"]:
            scores.append({"article_id": graph["article_id"], "keep": False, "reason": "no_triplets", "score": 0.0})
            logger.info("filter %s keep=False reason=no_triplets", graph["article_id"])
            continue
        result = score_graph(client, config, graph["text"], graph["triplets"], args.print_llm_io)
        keep = result["score"] >= config.questeval_threshold
        scores.append(
            {
                "article_id": graph["article_id"],
                "keep": keep,
                "reason": "keep" if keep else "below_threshold",
                "score": result["score"],
                "items": result["items"],
            }
        )
        logger.info("filter %s keep=%s score=%.3f", graph["article_id"], keep, result["score"])
        if keep:
            final.append(
                {
                    "article_id": graph["article_id"],
                    "text": graph["text"],
                    "triplets": graph["triplets"],
                    "triplet": graph["triplet"],
                    "questeval_score": result["score"],
                    "model": config.model,
                    "generated_at": now,
                }
            )
    write_jsonl(run_dir / "questeval_scores.jsonl", scores)
    write_jsonl(run_dir / "final.jsonl", final)
    write_json(
        run_dir / "run_summary.json",
        {
            "loaded_articles": len(articles),
            "source_sentences": len(kept),
            "graphs": len(graphs),
            "final": len(final),
            "threshold": config.questeval_threshold,
            "model": config.model,
            "artifacts": [
                "loaded_articles.jsonl",
                "sentences_raw.jsonl",
                "filter_decisions.jsonl",
                "source_sentences.jsonl",
                "graphs_raw.jsonl",
                "graphs.jsonl",
                "questeval_scores.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final), run_dir)
    if not final:
        raise RuntimeError("no graph-text pairs kept after filtering")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
