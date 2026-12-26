#!/usr/bin/env python3
"""CypherSmith: schema-to-ontology Text-to-Cypher synthesis and filtering."""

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
from lib.cypher import alignment_ok, syntax_ok
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.parse import (
    COMPLEXITY_LEVELS,
    ONTOLOGY_FORMATS,
    QUESTION_TYPES,
    TEMPERATURES,
    parse_generation,
    token_f1,
)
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
        if not raw.strip() and getattr(resp, "reasoning", None):
            raw = str(resp.reasoning)
        if print_llm_io:
            logger.info("=== %s RESPONSE BEGIN ===\n%s\n=== %s RESPONSE END ===", name.upper(), raw, name.upper())
        return raw
    raise RuntimeError(f"{name}: {last}")


def strip_query(text: str) -> str:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.split("\n", 1)[-1]
        if raw.endswith("```"):
            raw = raw[: -3]
    return raw.strip()


def context_prompt(instruction: str, ontology: str, question: str, reasoning: str) -> str:
    parts = [instruction.strip(), ""]
    if ontology:
        parts.extend(["Ontology:", ontology, ""])
    if question:
        parts.extend(["Question:", question, ""])
    if reasoning:
        parts.extend(["Reasoning:", reasoning, ""])
    parts.append("Return only the Cypher query, with no explanation.")
    return "\n".join(parts)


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
    rng = random.Random(config.random_seed)
    generate_tmpl = load_text_prompt(config.project_root, "generate")
    instruction = load_text_prompt(config.project_root, "task_instruction")

    logger.info("=== Stage 1: Load schemas ===")
    schemas = load_jsonl(config.schemas)[: config.n_examples]
    write_jsonl(run_dir / "loaded_schemas.jsonl", schemas)
    logger.info("schemas=%d", len(schemas))

    logger.info("=== Stage 2: Sample generation controls ===")
    controls = []
    for row in schemas:
        item = {
            "id": row["id"],
            "domain": row.get("domain"),
            "database_schema": row["database_schema"],
            "ontology_format": rng.choice(ONTOLOGY_FORMATS),
            "query_complexity_level": rng.choice(COMPLEXITY_LEVELS),
            "question_type": rng.choice(QUESTION_TYPES),
            "temperature": rng.choice(TEMPERATURES),
        }
        controls.append(item)
        logger.info(
            "sampled %s format=%s complexity=%s qtype=%s temp=%s",
            item["id"],
            item["ontology_format"][:24],
            item["query_complexity_level"][:24],
            item["question_type"][:24],
            item["temperature"],
        )
    write_jsonl(run_dir / "sampled_controls.jsonl", controls)

    logger.info("=== Stage 3: LLM synthesis ===")
    generated = []
    for item in controls:
        prompt = fill(
            generate_tmpl,
            ontology_format=item["ontology_format"],
            query_complexity_level=item["query_complexity_level"],
            question_type=item["question_type"],
            database_schema=item["database_schema"],
        )
        raw = chat(
            client,
            prompt=prompt,
            name=f"generate_{item['id']}",
            model=config.model,
            temperature=item["temperature"],
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        parsed = parse_generation(raw)
        rec = dict(item)
        rec["raw"] = raw
        rec["parse_ok"] = bool(parsed)
        if parsed:
            rec.update(parsed)
            rec["instruction"] = instruction
            logger.info("generated %s query=%s", item["id"], parsed["query"][:80].replace("\n", " "))
        else:
            logger.warning("parse fail %s preview=%s", item["id"], raw[:120].replace("\n", " "))
        generated.append(rec)
    write_jsonl(run_dir / "generated_raw.jsonl", generated)
    parsed_rows = [r for r in generated if r.get("parse_ok")]
    logger.info("parsed=%d/%d", len(parsed_rows), len(generated))

    logger.info("=== Stage 4: Syntax validation ===")
    syntax_kept, syntax_dropped = [], []
    for row in parsed_rows:
        ok, reason = syntax_ok(row["query"])
        out = dict(row)
        out["syntax_ok"] = ok
        out["syntax_reason"] = reason
        (syntax_kept if ok else syntax_dropped).append(out)
        logger.info("syntax %s ok=%s reason=%s", row["id"], ok, reason)
    write_jsonl(run_dir / "syntax_kept.jsonl", syntax_kept)
    write_jsonl(run_dir / "syntax_dropped.jsonl", syntax_dropped)
    logger.info("syntax kept=%d dropped=%d", len(syntax_kept), len(syntax_dropped))

    logger.info("=== Stage 5: Ontological alignment ===")
    aligned_kept, aligned_dropped = [], []
    for row in syntax_kept:
        ok, reason = alignment_ok(row["query"], row["ontology"])
        out = dict(row)
        out["align_ok"] = ok
        out["align_reason"] = reason
        (aligned_kept if ok else aligned_dropped).append(out)
        logger.info("align %s ok=%s reason=%s", row["id"], ok, reason)
    write_jsonl(run_dir / "aligned_kept.jsonl", aligned_kept)
    write_jsonl(run_dir / "aligned_dropped.jsonl", aligned_dropped)
    logger.info("aligned kept=%d dropped=%d", len(aligned_kept), len(aligned_dropped))

    logger.info("=== Stage 6: Likelihood-based semantic filter ===")
    scores = []
    final = []
    now = datetime.now(timezone.utc).isoformat()
    for row in aligned_kept:
        variants = {
            "full": (row["ontology"], row["question"], row["reasoning"]),
            "drop_o": ("", row["question"], row["reasoning"]),
            "drop_q": (row["ontology"], "", row["reasoning"]),
            "drop_r": (row["ontology"], row["question"], ""),
        }
        scored = {"id": row["id"], "gold_query": row["query"]}
        for name, (onto, ques, reas) in variants.items():
            prompt = context_prompt(instruction, onto, ques, reas)
            pred = strip_query(
                chat(
                    client,
                    prompt=prompt,
                    name=f"score_{row['id']}_{name}",
                    model=config.model,
                    temperature=0.0,
                    max_tokens=config.score_max_tokens,
                    reasoning=config.reasoning,
                    print_llm_io=args.print_llm_io,
                )
            )
            scored[f"pred_{name}"] = pred
            scored[f"score_{name}"] = token_f1(pred, row["query"])
        reduced_min = min(scored["score_drop_o"], scored["score_drop_q"], scored["score_drop_r"])
        keep = scored["score_full"] >= reduced_min
        scored["reduced_min"] = reduced_min
        scored["keep"] = keep
        scores.append(scored)
        logger.info(
            "likelihood %s full=%.3f min_reduced=%.3f keep=%s",
            row["id"],
            scored["score_full"],
            reduced_min,
            keep,
        )
        if keep:
            final.append(
                {
                    "id": row["id"],
                    "instruction": instruction,
                    "ontology": row["ontology"],
                    "question": row["question"],
                    "reasoning": row["reasoning"],
                    "query": row["query"],
                    "ontology_format": row["ontology_format"],
                    "query_complexity_level": row["query_complexity_level"],
                    "question_type": row["question_type"],
                    "temperature": row["temperature"],
                    "likelihood_full": scored["score_full"],
                    "model": config.model,
                    "generated_at": now,
                }
            )
    write_jsonl(run_dir / "likelihood_scores.jsonl", scores)
    write_jsonl(run_dir / "final.jsonl", final)
    summary = {
        "n_schemas": len(schemas),
        "n_parsed": len(parsed_rows),
        "n_syntax_kept": len(syntax_kept),
        "n_aligned_kept": len(aligned_kept),
        "n_final": len(final),
        "model": config.model,
        "artifacts": [
            "loaded_schemas.jsonl",
            "sampled_controls.jsonl",
            "generated_raw.jsonl",
            "syntax_kept.jsonl",
            "syntax_dropped.jsonl",
            "aligned_kept.jsonl",
            "aligned_dropped.jsonl",
            "likelihood_scores.jsonl",
            "final.jsonl",
        ],
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("=== Done: final=%d run_dir=%s ===", len(final), run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
