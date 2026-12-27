#!/usr/bin/env python3
"""DiFRa: concept-conditioned, KG-checked QA generation."""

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

from lib.concepts import answer_supported, corpus_topics, extract_concepts, grounded_concepts, numbers_supported
from lib.config import bind_run_output_dir, load_config
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.parse import as_list, extract_json, only_triples, triples_to_text
from common_lib.llm import make_client

logger = logging.getLogger(__name__)


def setup_logging(config) -> None:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    logger.handlers.clear()
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    logger.addHandler(console)
    file_handler = logging.FileHandler(config.run_log, "w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    logger.addHandler(file_handler)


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


def parse_list(raw: str) -> list:
    try:
        return as_list(extract_json(raw))
    except Exception:  # noqa: BLE001
        return []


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
    llm = dict(
        model=config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        reasoning=config.reasoning,
        print_llm_io=args.print_llm_io,
    )
    now = datetime.now(timezone.utc).isoformat()

    logger.info("=== Stage 1: Load contexts ===")
    loaded = load_jsonl(config.contexts)
    contexts = [row for row in loaded if len(str(row.get("context") or "").split()) >= 20][:3]
    write_jsonl(run_dir / "contexts.jsonl", contexts)
    logger.info("loaded=%d kept=%d", len(loaded), len(contexts))

    logger.info("=== Stage 2: Concept construction ===")
    topic_words = corpus_topics([row["context"] for row in contexts], config.top_topics)
    logger.info("corpus topics=%s", topic_words)
    concept_rows = []
    for row in contexts:
        extracted = extract_concepts(row["context"], config.top_topics, config.top_keywords, topic_words)
        concept_rows.append({"id": row["id"], "context": row["context"], **extracted})
        logger.info("concepts %s topics=%s keywords=%s", row["id"], extracted["topics"], extracted["keywords"])
    write_jsonl(run_dir / "concepts.jsonl", concept_rows)

    logger.info("=== Stage 3: Concept diversification ===")
    diversify_prompt = load_text_prompt(config.project_root, "diversify")
    diffused = []
    for row in concept_rows:
        raw = chat(
            client,
            prompt=fill(diversify_prompt, context=row["context"], concepts=", ".join(row["concepts"])),
            name=f"diversify:{row['id']}",
            **llm,
        )
        phrases = [str(item).strip() for item in parse_list(raw) if str(item).strip()]
        phrases = grounded_concepts(phrases, row["context"], row["concepts"])
        diffused.append({**row, "diffused_concepts": phrases, "concepts_str": " ".join(sorted(set(phrases)))})
        logger.info("diffused %s n=%d", row["id"], len(phrases))
    write_jsonl(run_dir / "diffused_concepts.jsonl", diffused)

    logger.info("=== Stage 4: Knowledge graph construction ===")
    kg_prompt = load_text_prompt(config.project_root, "extract_kg")
    raw_graphs = []
    for row in diffused:
        raw = chat(
            client,
            prompt=fill(kg_prompt, context=row["context"]),
            name=f"kg:{row['id']}",
            **llm,
        )
        triples = only_triples(parse_list(raw))
        raw_graphs.append({**row, "triples": triples})
        logger.info("kg %s triples=%d", row["id"], len(triples))
    write_jsonl(run_dir / "kg_raw.jsonl", raw_graphs)

    logger.info("=== Stage 5: Knowledge graph refinement ===")
    refine_prompt = load_text_prompt(config.project_root, "refine_kg")
    refined_graphs = []
    for row in raw_graphs:
        raw = chat(
            client,
            prompt=fill(refine_prompt, context=row["context"], triples=triples_to_text(row["triples"])),
            name=f"refine:{row['id']}",
            **llm,
        )
        triples = only_triples(parse_list(raw)) or row["triples"]
        refined_graphs.append({**row, "refined_triples": triples, "open_model_refiment_triples": triples})
        logger.info("refine %s triples=%d", row["id"], len(triples))
    write_jsonl(run_dir / "kg_refined.jsonl", refined_graphs)

    logger.info("=== Stage 6: QA generation ===")
    qa_prompt = load_text_prompt(config.project_root, "generate_qa")
    example = '[{"question": "Question 1", "answer": "Answer 1"}, {"question": "Question 2", "answer": "Answer 2"}]'
    qa_rows = []
    for row in refined_graphs:
        raw = chat(
            client,
            prompt=fill(
                qa_prompt,
                num_qa_pairs=config.n_qa,
                output_example=example,
                context=row["context"],
                concepts=row["concepts_str"],
                kgs=triples_to_text(row["refined_triples"]),
            ),
            name=f"qa:{row['id']}",
            **llm,
        )
        pairs = []
        for item in parse_list(raw):
            if not isinstance(item, dict):
                continue
            question = str(item.get("question") or item.get("q") or "").strip()
            answer = str(item.get("answer") or item.get("a") or "").strip()
            if question and answer:
                pairs.append({"question": question, "answer": answer})
        qa_rows.append({**row, "qa": pairs})
        logger.info("qa %s pairs=%d", row["id"], len(pairs))
    write_jsonl(run_dir / "qa_raw.jsonl", qa_rows)

    logger.info("=== Stage 7: Factual filter ===")
    fact_prompt = load_text_prompt(config.project_root, "fact_check")
    decisions = []
    final_rows = []
    for row in qa_rows:
        for i, pair in enumerate(row["qa"], start=1):
            supported = answer_supported(pair["answer"], row["context"]) and numbers_supported(pair["answer"], row["context"])
            consistent = False
            if supported and len(pair["question"].split()) >= 4:
                raw = chat(
                    client,
                    prompt=fill(
                        fact_prompt,
                        context=row["context"],
                        kgs=triples_to_text(row["refined_triples"]),
                        question=pair["question"],
                        answer=pair["answer"],
                    ),
                    name=f"fact:{row['id']}-{i}",
                    **llm,
                )
                try:
                    payload = extract_json(raw)
                    consistent = bool(isinstance(payload, dict) and payload.get("consistent") is True)
                except Exception:  # noqa: BLE001
                    consistent = False
            keep = supported and consistent
            decisions.append(
                {
                    "context_id": row["id"],
                    "question": pair["question"],
                    "answer": pair["answer"],
                    "supported": supported,
                    "consistent": consistent,
                    "keep": keep,
                }
            )
            if keep:
                final_rows.append(
                    {
                        "id": f"{row['id']}-qa-{i}",
                        "context_id": row["id"],
                        "context": row["context"],
                        "question": pair["question"],
                        "answer": pair["answer"],
                        "concepts": row["diffused_concepts"],
                        "triples": row["refined_triples"],
                        "model": config.model,
                        "generated_at": now,
                    }
                )
        logger.info("filter %s kept=%d", row["id"], sum(1 for d in decisions if d["context_id"] == row["id"] and d["keep"]))
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)
    write_jsonl(run_dir / "final.jsonl", final_rows)
    write_json(
        run_dir / "run_summary.json",
        {
            "contexts": len(contexts),
            "qa_raw": sum(len(row["qa"]) for row in qa_rows),
            "final": len(final_rows),
            "model": config.model,
            "n_qa": config.n_qa,
        },
    )
    logger.info("done final=%d run_dir=%s", len(final_rows), run_dir)
    return 0 if final_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
