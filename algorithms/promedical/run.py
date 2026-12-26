#!/usr/bin/env python3
"""ProMedical: medical instruction curation, rubric synthesis, preference labeling."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.dedup import greedy_dedup
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.parse import (
    CATEGORY_DEFINITIONS,
    TAXONOMY,
    extract_json_object,
    flatten_rubric,
    normalize_text,
    parse_category,
    parse_difficulty,
    prefer,
    score_from_eval,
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


def rules_blob(rubric: dict) -> str:
    return json.dumps(rubric, ensure_ascii=False, indent=2)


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
    prompts = {name: load_text_prompt(config.project_root, name) for name in (
        "difficulty", "classify", "respond", "rubric", "hitl", "judge"
    )}

    logger.info("=== Stage 1: Load instructions ===")
    instructions = load_jsonl(config.instructions)
    bench = load_jsonl(config.bench)
    write_jsonl(run_dir / "loaded_instructions.jsonl", instructions)
    write_jsonl(run_dir / "loaded_bench.jsonl", bench)
    logger.info("instructions=%d bench=%d", len(instructions), len(bench))

    logger.info("=== Stage 2: Semantic deduplication ===")
    dedup_kept, dedup_dropped, pairs = greedy_dedup(
        instructions, retention=config.retention, threshold=config.sim_threshold
    )
    write_jsonl(run_dir / "dedup_pairs.jsonl", pairs)
    write_jsonl(run_dir / "dedup_kept.jsonl", dedup_kept)
    write_jsonl(run_dir / "dedup_dropped.jsonl", dedup_dropped)
    logger.info("dedup pairs=%d kept=%d dropped=%d", len(pairs), len(dedup_kept), len(dedup_dropped))

    logger.info("=== Stage 3: Difficulty curation ===")
    difficulty_rows, difficulty_kept = [], []
    for row in dedup_kept:
        raw = chat(
            client,
            prompt=fill(prompts["difficulty"], question=row["instruction"]),
            name=f"difficulty_{row['id']}",
            model=config.model,
            temperature=0.0,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        score, reason = parse_difficulty(raw)
        item = dict(row)
        item["difficulty"] = score
        item["difficulty_reason"] = reason
        difficulty_rows.append(item)
        keep = score is not None and config.min_difficulty <= score <= config.max_difficulty
        logger.info("difficulty %s score=%s keep=%s", row["id"], score, keep)
        if keep:
            difficulty_kept.append(item)
    write_jsonl(run_dir / "difficulty_scores.jsonl", difficulty_rows)
    write_jsonl(run_dir / "difficulty_kept.jsonl", difficulty_kept)
    logger.info("difficulty kept=%d/%d", len(difficulty_kept), len(difficulty_rows))

    logger.info("=== Stage 4: Category classification ===")
    classified = []
    for row in difficulty_kept:
        raw = chat(
            client,
            prompt=fill(
                prompts["classify"],
                category_definitions=CATEGORY_DEFINITIONS,
                question=row["instruction"],
            ),
            name=f"classify_{row['id']}",
            model=config.model,
            temperature=0.0,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        category, reason = parse_category(raw)
        item = dict(row)
        item["category"] = category
        item["major_category"] = TAXONOMY.get(category, "Special")
        item["category_reason"] = reason
        classified.append(item)
        logger.info("classify %s -> %s / %s", row["id"], item["major_category"], category)
    write_jsonl(run_dir / "classified.jsonl", classified)

    logger.info("=== Stage 5: Decontamination ===")
    bench_norm = {normalize_text(row["instruction"]) for row in bench}
    decontam_kept, decontam_dropped = [], []
    for row in classified:
        item = dict(row)
        hit = normalize_text(row["instruction"]) in bench_norm
        item["bench_overlap"] = hit
        (decontam_dropped if hit else decontam_kept).append(item)
        logger.info("decontam %s overlap=%s", row["id"], hit)
    write_jsonl(run_dir / "decontam_kept.jsonl", decontam_kept)
    write_jsonl(run_dir / "decontam_dropped.jsonl", decontam_dropped)
    logger.info("decontam kept=%d dropped=%d", len(decontam_kept), len(decontam_dropped))

    logger.info("=== Stage 6: Response generation ===")
    responses = []
    for row in decontam_kept:
        for k in range(config.n_responses):
            raw = chat(
                client,
                prompt=fill(prompts["respond"], instruction=row["instruction"]),
                name=f"respond_{row['id']}_{k}",
                model=config.model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            rec = {
                "id": row["id"],
                "response_id": f"{row['id']}_r{k}",
                "instruction": row["instruction"],
                "response": raw.strip(),
            }
            responses.append(rec)
            logger.info("response %s chars=%d", rec["response_id"], len(rec["response"]))
    write_jsonl(run_dir / "responses.jsonl", responses)

    logger.info("=== Stage 7: Rubric construction + HITL audit ===")
    rubrics_raw, rubrics_audited = [], []
    rubric_by_id = {}
    for row in decontam_kept:
        raw = chat(
            client,
            prompt=fill(prompts["rubric"], instruction=row["instruction"]),
            name=f"rubric_{row['id']}",
            model=config.model,
            temperature=0.2,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        parsed = extract_json_object(raw) or {"main": [], "excellence": [], "safety": [], "raw": raw}
        rubrics_raw.append({"id": row["id"], "rubric": parsed})
        audited_raw = chat(
            client,
            prompt=fill(prompts["hitl"], instruction=row["instruction"], rubric=rules_blob(parsed)),
            name=f"hitl_{row['id']}",
            model=config.model,
            temperature=0.0,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        audited = extract_json_object(audited_raw) or parsed
        rubrics_audited.append({"id": row["id"], "rubric": audited})
        rubric_by_id[row["id"]] = audited
        logger.info("rubric %s main=%d excellence=%d safety=%d", row["id"],
                    len(audited.get("main") or []), len(audited.get("excellence") or []), len(audited.get("safety") or []))
    write_jsonl(run_dir / "rubrics_raw.jsonl", rubrics_raw)
    write_jsonl(run_dir / "rubrics_audited.jsonl", rubrics_audited)

    logger.info("=== Stage 8: Hierarchical labeling ===")
    labels = []
    scores_by_resp = {}
    for rec in responses:
        rubric = rubric_by_id.get(rec["id"], {})
        prompt = fill(
            prompts["judge"],
            instruction=rec["instruction"],
            rules=json.dumps(flatten_rubric(rubric), ensure_ascii=False, indent=2),
            answer=rec["response"],
        )
        parsed = None
        raw = ""
        for attempt in range(1, 3):
            raw = chat(
                client,
                prompt=prompt,
                name=f"judge_{rec['response_id']}",
                model=config.model,
                temperature=0.0,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            parsed = extract_json_object(raw)
            if parsed:
                break
            logger.warning("judge parse fail %s attempt %d preview=%s", rec["response_id"], attempt, raw[:160].replace("\n", " "))
        scores = score_from_eval(parsed)
        item = dict(rec)
        item["eval"] = parsed
        item["eval_raw"] = raw
        item["scores"] = scores
        labels.append(item)
        scores_by_resp[rec["response_id"]] = item
        logger.info("label %s S1=%.2f S2=%.2f S3=%.2f", rec["response_id"], scores["S1"], scores["S2"], scores["S3"])
    write_jsonl(run_dir / "labels.jsonl", labels)

    now = datetime.now(timezone.utc).isoformat()
    final = []
    by_id = {}
    for rec in decontam_kept:
        by_id[rec["id"]] = rec
    grouped = {}
    for rec in labels:
        grouped.setdefault(rec["id"], []).append(rec)
    for inst_id, cands in grouped.items():
        if len(cands) < 2:
            continue
        a, b = cands[0], cands[1]
        cmp = prefer(a["scores"], b["scores"])
        chosen, rejected = (a, b) if cmp <= 0 else (b, a)
        src = by_id[inst_id]
        final.append(
            {
                "id": inst_id,
                "instruction": src["instruction"],
                "source": src.get("source"),
                "category": src.get("category"),
                "major_category": src.get("major_category"),
                "difficulty": src.get("difficulty"),
                "rubric": rubric_by_id.get(inst_id),
                "chosen": chosen["response"],
                "rejected": rejected["response"],
                "chosen_scores": chosen["scores"],
                "rejected_scores": rejected["scores"],
                "model": config.model,
                "generated_at": now,
            }
        )
    write_jsonl(run_dir / "final.jsonl", final)
    summary = {
        "n_loaded": len(instructions),
        "n_dedup_kept": len(dedup_kept),
        "n_difficulty_kept": len(difficulty_kept),
        "n_classified": len(classified),
        "n_decontam_kept": len(decontam_kept),
        "n_responses": len(responses),
        "n_final": len(final),
        "model": config.model,
        "artifacts": [
            "loaded_instructions.jsonl",
            "dedup_kept.jsonl",
            "difficulty_kept.jsonl",
            "classified.jsonl",
            "decontam_kept.jsonl",
            "responses.jsonl",
            "rubrics_audited.jsonl",
            "labels.jsonl",
            "final.jsonl",
        ],
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("=== Done: final=%d run_dir=%s ===", len(final), run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
