#!/usr/bin/env python3
"""LegalDrill: diagnosis-driven legal preference-pair synthesis."""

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
from lib.curate import ERROR_TAXONOMY, context_agnostic_ok, dedup_bank, preprocess_item
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.parse import as_dict, extract_final_answer, extract_json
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


def correctness_score(raw: str) -> tuple[str, float]:
    label = ""
    conf = 0.5
    try:
        payload = as_dict(extract_json(raw))
        label = str(payload.get("label") or "").strip().lower()
        conf = float(payload.get("confidence", 0.5))
    except Exception:  # noqa: BLE001
        text = (raw or "").strip().lower()
        if "incorrect" in text:
            label = "incorrect"
        elif "correct" in text:
            label = "correct"
    conf = min(1.0, max(0.0, conf))
    if label == "correct":
        return label, conf
    if label == "incorrect":
        return label, 1.0 - conf
    return label or "unknown", 0.5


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
    rng = random.Random(7)
    now = datetime.now(timezone.utc).isoformat()
    prompts = {name: load_text_prompt(config.project_root, name) for name in ("student", "audit", "rejected", "chosen", "verify")}
    taxonomy = ", ".join(ERROR_TAXONOMY)

    logger.info("=== Stage 1: Load and preprocess ===")
    raw_items = load_jsonl(config.items)
    write_jsonl(run_dir / "loaded.jsonl", raw_items)
    contexts = []
    skipped = 0
    for item in raw_items:
        row = preprocess_item(item, config.snippet_top_k)
        if not row:
            skipped += 1
            logger.info("skip invalid item %s", item.get("id"))
            continue
        contexts.append(row)
        logger.info(
            "context %s task=%s snippets=%d chars=%d",
            row["id"],
            row["task"],
            len(row["retrieved_snippets"]),
            len(row["contract"]),
        )
    write_jsonl(run_dir / "contexts.jsonl", contexts)
    logger.info("loaded=%d kept=%d skipped=%d", len(raw_items), len(contexts), skipped)

    logger.info("=== Stage 2: Exploration ===")
    explorations = []
    for item in contexts:
        raw = chat(
            client,
            prompt=fill(prompts["student"], contract=item["contract"], question=item["question"]),
            name=f"student:{item['id']}",
            model=config.model,
            temperature=config.student_temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        pred = extract_final_answer(raw)
        rec = {**item, "student_response": raw, "student_answer": pred, "matches_gold": pred == item["ground_truth"]}
        explorations.append(rec)
        logger.info("explore %s pred=%s gold=%s preview=%s", item["id"], pred or "?", item["ground_truth"], raw[:90].replace("\n", " "))
    write_jsonl(run_dir / "exploration.jsonl", explorations)

    logger.info("=== Stage 3: Diagnosis and error bank ===")
    diagnoses = []
    bank_raw = []
    for item in explorations:
        raw = chat(
            client,
            prompt=fill(
                prompts["audit"],
                taxonomy=taxonomy,
                contract=item["contract"],
                question=item["question"],
                ground_truth=item["ground_truth"],
                student_answer=item["student_response"],
            ),
            name=f"audit:{item['id']}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        try:
            payload = as_dict(extract_json(raw))
        except Exception as exc:  # noqa: BLE001
            logger.warning("audit parse fail %s: %s", item["id"], exc)
            payload = {}
        instruction = str(payload.get("reproduction_instruction") or "").strip()
        error_types = payload.get("error_types") if isinstance(payload.get("error_types"), list) else []
        rec = {
            "id": item["id"],
            "status": str(payload.get("status") or ("CORRECT" if item["matches_gold"] else "INCORRECT_ANSWER")),
            "error_types": [str(x) for x in error_types],
            "generic_summary": str(payload.get("generic_summary") or "").strip(),
            "reproduction_instruction": instruction,
            "context_agnostic": context_agnostic_ok(instruction, item["contract"], item["question"]),
            "raw": raw,
        }
        diagnoses.append(rec)
        if instruction:
            bank_raw.append(
                {
                    "id": f"err-{item['id']}",
                    "source_id": item["id"],
                    "error_types": rec["error_types"] or ["Logical leap"],
                    "generic_summary": rec["generic_summary"] or instruction,
                    "reproduction_instruction": instruction,
                    "context_agnostic": rec["context_agnostic"],
                }
            )
        logger.info("diagnose %s status=%s types=%s agnostic=%s", item["id"], rec["status"], rec["error_types"], rec["context_agnostic"])
    write_jsonl(run_dir / "diagnoses.jsonl", diagnoses)
    bank = dedup_bank(bank_raw)
    if not bank:
        bank = [
            {
                "id": "err-fallback",
                "source_id": "taxonomy",
                "error_types": ["Missing condition"],
                "generic_summary": "Treat a limited right as absolute by ignoring a limiting condition.",
                "reproduction_instruction": "Identify a condition in the text that limits a right, and generate a response that treats the right as absolute by deliberately ignoring that condition.",
                "context_agnostic": True,
            }
        ]
        logger.info("error bank empty; inserted taxonomy fallback instruction")
    write_jsonl(run_dir / "error_bank.jsonl", bank)
    logger.info("error bank size=%d from raw=%d", len(bank), len(bank_raw))

    logger.info("=== Stage 4: Targeted generation ===")
    pairs = []
    for item in contexts:
        chosen_errs = [rng.choice(bank) for _ in range(config.k)]
        if len(bank) >= config.k:
            chosen_errs = rng.sample(bank, k=config.k)
        for k_i, err in enumerate(chosen_errs, start=1):
            opposite = "No" if item["ground_truth"] == "Yes" else "Yes"
            rejected = ""
            for retry in range(2):
                rejected = chat(
                    client,
                    prompt=fill(
                        prompts["rejected"],
                        contract=item["contract"],
                        question=item["question"],
                        ground_truth=item["ground_truth"],
                        error_types=", ".join(err["error_types"]),
                        generic_summary=err["generic_summary"],
                        reproduction_instruction=err["reproduction_instruction"],
                    ),
                    name=f"rejected:{item['id']}:{k_i}:{retry+1}",
                    model=config.model,
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                    reasoning=config.reasoning,
                    print_llm_io=args.print_llm_io,
                )
                if extract_final_answer(rejected) == opposite:
                    break
                logger.info("rejected answer retry %s k=%d got=%s want=%s", item["id"], k_i, extract_final_answer(rejected) or "?", opposite)
            chosen = ""
            for retry in range(2):
                chosen = chat(
                    client,
                    prompt=fill(
                        prompts["chosen"],
                        contract=item["contract"],
                        question=item["question"],
                        ground_truth=item["ground_truth"],
                        error_types=", ".join(err["error_types"]),
                        generic_summary=err["generic_summary"],
                        reproduction_instruction=err["reproduction_instruction"],
                        rejected=rejected,
                    ),
                    name=f"chosen:{item['id']}:{k_i}:{retry+1}",
                    model=config.model,
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                    reasoning=config.reasoning,
                    print_llm_io=args.print_llm_io,
                )
                if extract_final_answer(chosen) == item["ground_truth"]:
                    break
                logger.info("chosen answer retry %s k=%d got=%s want=%s", item["id"], k_i, extract_final_answer(chosen) or "?", item["ground_truth"])
            rec = {
                "id": f"{item['id']}-k{k_i}",
                "source_id": item["id"],
                "task": item["task"],
                "contract": item["contract"],
                "question": item["question"],
                "ground_truth": item["ground_truth"],
                "error_id": err["id"],
                "error_types": err["error_types"],
                "generic_summary": err["generic_summary"],
                "error_instruction": err["reproduction_instruction"],
                "rejected": rejected,
                "chosen": chosen,
                "rejected_answer": extract_final_answer(rejected),
                "chosen_answer": extract_final_answer(chosen),
            }
            if not rejected.strip() or not chosen.strip():
                logger.info("drop empty pair %s", rec["id"])
                continue
            if rec["chosen_answer"] != item["ground_truth"] or rec["rejected_answer"] == item["ground_truth"]:
                logger.info(
                    "drop polarity mismatch %s chosen=%s rejected=%s gold=%s",
                    rec["id"],
                    rec["chosen_answer"] or "?",
                    rec["rejected_answer"] or "?",
                    item["ground_truth"],
                )
                continue
            pairs.append(rec)
            logger.info("pair %s chosen=%s rejected=%s", rec["id"], rec["chosen_answer"] or "?", rec["rejected_answer"] or "?")
    write_jsonl(run_dir / "pairs_raw.jsonl", pairs)

    logger.info("=== Stage 5: Self-reflective verification ===")
    scores = []
    decisions = []
    for pair in pairs:
        s_vals = {}
        labels = {}
        for side in ("chosen", "rejected"):
            raw = chat(
                client,
                prompt=fill(
                    prompts["verify"],
                    contract=pair["contract"],
                    question=pair["question"],
                    candidate=pair[side],
                ),
                name=f"verify:{pair['id']}:{side}",
                model=config.model,
                temperature=0.0,
                max_tokens=256,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            label, score = correctness_score(raw)
            s_vals[side] = score
            labels[side] = label
        difficulty = s_vals["rejected"] - s_vals["chosen"]
        rec = {
            **pair,
            "label_chosen": labels["chosen"],
            "label_rejected": labels["rejected"],
            "s_chosen": s_vals["chosen"],
            "s_rejected": s_vals["rejected"],
            "difficulty": difficulty,
        }
        scores.append(rec)
        keep = difficulty > config.tau
        decisions.append({"id": pair["id"], "difficulty": difficulty, "tau": config.tau, "keep": keep, "fallback": False})
        logger.info("score %s s+=%.3f s-=%.3f DS=%.3f keep=%s", pair["id"], s_vals["chosen"], s_vals["rejected"], difficulty, keep)

    kept = [row for row, dec in zip(scores, decisions) if dec["keep"]]
    if not kept and scores:
        best = max(scores, key=lambda row: row["difficulty"])
        kept = [best]
        for dec in decisions:
            if dec["id"] == best["id"]:
                dec["keep"] = True
                dec["fallback"] = True
        logger.info("no pair exceeded tau; kept max-DS fallback %s", best["id"])

    final_rows = []
    for row in kept:
        final_rows.append(
            {
                "id": row["id"],
                "source_id": row["source_id"],
                "task": row["task"],
                "contract": row["contract"],
                "question": row["question"],
                "ground_truth": row["ground_truth"],
                "error_instruction": row["error_instruction"],
                "error_types": row["error_types"],
                "chosen": row["chosen"],
                "rejected": row["rejected"],
                "sft_target": row["chosen"],
                "s_chosen": row["s_chosen"],
                "s_rejected": row["s_rejected"],
                "difficulty": row["difficulty"],
                "model": config.model,
                "generated_at": now,
            }
        )
    write_jsonl(run_dir / "scores.jsonl", scores)
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)
    write_jsonl(run_dir / "final.jsonl", final_rows)
    write_json(
        run_dir / "run_summary.json",
        {
            "loaded": len(raw_items),
            "contexts": len(contexts),
            "explorations": len(explorations),
            "diagnoses": len(diagnoses),
            "error_bank": len(bank),
            "pairs_raw": len(pairs),
            "kept": len(final_rows),
            "k": config.k,
            "tau": config.tau,
            "model": config.model,
            "artifacts": [
                "loaded.jsonl",
                "contexts.jsonl",
                "exploration.jsonl",
                "diagnoses.jsonl",
                "error_bank.jsonl",
                "pairs_raw.jsonl",
                "scores.jsonl",
                "filter_decisions.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final_rows), run_dir)
    return 0 if final_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
