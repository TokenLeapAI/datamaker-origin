#!/usr/bin/env python3
"""BoostQA: diverse mid-training QA synthesis."""

from __future__ import annotations

import argparse
import logging
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.filters import format_essay, format_mcq, ngrams, token_jaccard
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.parse import as_dict, as_list, extract_json
from common_lib.llm import make_client

logger = logging.getLogger(__name__)

STEM = {
    "Mathematics",
    "Physics",
    "Chemistry",
    "Computer Science and Technology",
    "Biology",
    "Clinical Medicine",
}
TIER_TO_H = {
    "basic": "H1",
    "standard": "H2",
    "improvement": "H3",
    "challenge": "H4",
    "extreme": "H5",
}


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


def seed_text(item: dict) -> str:
    return str(item.get("text") or item.get("question") or "")


def parse_letter(raw: str) -> str | None:
    import re

    text = raw or ""
    patterns = [
        r"correct answer is\s*\**([A-D])",
        r"answer is\s*\**([A-D])",
        r"Answer:\s*\**([A-D])",
    ]
    for pat in patterns:
        match = re.search(pat, text, flags=re.I)
        if match:
            return match.group(1).upper()
    letters = re.findall(r"\b([A-D])\b", text)
    return letters[-1].upper() if letters else None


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
    rng = random.Random(config.seed)
    now = datetime.now(timezone.utc).isoformat()
    prompts = {
        name: load_text_prompt(config.project_root, name)
        for name in (
            "discipline",
            "difficulty",
            "probe",
            "multigrade_mcq",
            "multigrade_essay",
            "highdiff_mcq",
            "refine_mcq",
            "refine_essay",
        )
    }

    logger.info("=== Stage 1: Load seeds and benchmark ===")
    seeds = load_jsonl(config.seeds)
    probe_items = load_jsonl(config.probe)
    benchmark = load_jsonl(config.benchmark)
    write_jsonl(run_dir / "loaded_seeds.jsonl", seeds)
    write_jsonl(run_dir / "benchmark.jsonl", benchmark)
    logger.info("seeds=%d probe=%d benchmark=%d", len(seeds), len(probe_items), len(benchmark))

    logger.info("=== Stage 2: Annotate discipline and difficulty ===")
    annotations = []
    for item in seeds:
        data = seed_text(item)
        disc_raw = chat(
            client,
            prompt=fill(prompts["discipline"], Data=data),
            name=f"discipline:{item['id']}",
            model=config.model,
            temperature=0.0,
            max_tokens=256,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        diff_raw = chat(
            client,
            prompt=fill(prompts["difficulty"], Data=data),
            name=f"difficulty:{item['id']}",
            model=config.model,
            temperature=0.0,
            max_tokens=256,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        try:
            disc = as_dict(extract_json(disc_raw))
        except Exception:  # noqa: BLE001
            disc = {}
        try:
            diff = as_dict(extract_json(diff_raw))
        except Exception:  # noqa: BLE001
            diff = {}
        discipline = str(disc.get("primary_discipline") or "Other")
        tier = str(diff.get("difficulty_tier") or "other").lower()
        rec = {
            "id": item["id"],
            "discipline": discipline,
            "difficulty_tier": tier,
            "level": TIER_TO_H.get(tier, "H0"),
            "discipline_raw": disc_raw,
            "difficulty_raw": diff_raw,
        }
        annotations.append(rec)
        item["discipline"] = discipline
        item["difficulty_tier"] = tier
        item["level"] = rec["level"]
        logger.info("anno %s discipline=%s level=%s", item["id"], discipline, rec["level"])
    write_jsonl(run_dir / "annotations.jsonl", annotations)

    logger.info("=== Stage 3: Miniature model probe ===")
    probe_rows = []
    by_disc: dict[str, list[int]] = defaultdict(list)
    for item in probe_items:
        raw = chat(
            client,
            prompt=fill(prompts["probe"], question=item["question"]),
            name=f"probe:{item['id']}",
            model=config.model,
            temperature=0.0,
            max_tokens=512,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        pred = parse_letter(raw)
        correct = int(pred == item.get("gold"))
        probe_rows.append({"id": item["id"], "discipline": item["discipline"], "pred": pred, "gold": item.get("gold"), "correct": correct, "response": raw})
        by_disc[item["discipline"]].append(correct)
        logger.info("probe %s pred=%s gold=%s correct=%d", item["id"], pred, item.get("gold"), correct)
    probe_summary = {disc: sum(vals) / max(1, len(vals)) for disc, vals in by_disc.items()}
    mean_acc = sum(probe_summary.values()) / max(1, len(probe_summary))
    weak = {disc for disc, acc in probe_summary.items() if acc <= mean_acc}
    write_jsonl(run_dir / "probe_results.jsonl", probe_rows)
    write_json(run_dir / "probe_summary.json", {"accuracy": probe_summary, "mean": mean_acc, "weak": sorted(weak)})
    logger.info("probe accuracy=%s weak=%s", probe_summary, sorted(weak))

    logger.info("=== Stage 4: Seed upsampling ===")
    upsampled = []
    for item in seeds:
        copies = 1
        if item.get("discipline") in STEM or item.get("discipline") in weak:
            copies += 1
        if item.get("level") in {"H4", "H5"}:
            copies += 1
        for i in range(copies):
            rec = dict(item)
            rec["upsample_copy"] = i
            upsampled.append(rec)
            logger.info("upsample %s copy=%d discipline=%s level=%s", item["id"], i, item.get("discipline"), item.get("level"))
    write_jsonl(run_dir / "upsampled_seeds.jsonl", upsampled)

    logger.info("=== Stage 5: Multi-grade and high-difficulty synthesis ===")
    roles = ["high school", "college", "graduate"]
    jobs = []
    for idx, item in enumerate(seeds):
        qtype = "multiple_choice" if idx % 2 == 0 else "essay_question"
        jobs.append({"seed": item, "mode": "multi_grade", "role": roles[idx % 3], "qtype": qtype})
    hard_seed = next((s for s in upsampled if s.get("level") in {"H4", "H5"} or s.get("discipline") in STEM), seeds[0])
    jobs.append({"seed": hard_seed, "mode": "high_difficulty", "role": "graduate", "qtype": "multiple_choice"})

    raw_rows = []
    parsed_rows = []
    for j, job in enumerate(jobs, start=1):
        item = job["seed"]
        if job["mode"] == "high_difficulty":
            template = prompts["highdiff_mcq"]
            prompt = fill(template, Seed_Format=item.get("seed_format", "QA pair"), Number=config.n_expand)
            prompt = prompt.replace("{Seed data}", seed_text(item)).replace("{Seed Data}", seed_text(item))
        elif job["qtype"] == "essay_question":
            prompt = fill(
                prompts["multigrade_essay"],
                Role_Assigner=job["role"],
                Seed_Format=item.get("seed_format", "QA pair"),
                Number=config.n_expand,
            ).replace("{Seed Data}", seed_text(item))
        else:
            prompt = fill(
                prompts["multigrade_mcq"],
                Role_Assigner=job["role"],
                Seed_Format=item.get("seed_format", "QA pair"),
                Number=config.n_expand,
            ).replace("{Seed Data}", seed_text(item))
        payload = []
        raw = ""
        for attempt in range(1, 3):
            raw = chat(
                client,
                prompt=prompt,
                name=f"synth:{j}:{attempt}",
                model=config.model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            try:
                payload = as_list(extract_json(raw))
                if payload:
                    break
            except Exception:  # noqa: BLE001
                payload = []
            logger.info("synth parse fail job=%d attempt=%d", j, attempt)
        raw_rows.append({"job": j, "seed_id": item["id"], "mode": job["mode"], "role": job["role"], "qtype": job["qtype"], "response": raw})
        kept = 0
        for cand in payload:
            if not isinstance(cand, dict):
                continue
            formatted = format_mcq(cand) if job["qtype"] == "multiple_choice" else format_essay(cand)
            if not formatted:
                logger.info("drop generated item job=%d", j)
                continue
            formatted.update(
                {
                    "id": f"syn-{j}-{kept+1}",
                    "seed_id": item["id"],
                    "synth_mode": job["mode"],
                    "role": job["role"],
                    "discipline": item.get("discipline"),
                    "level": item.get("level"),
                }
            )
            parsed_rows.append(formatted)
            kept += 1
            logger.info("synth %s type=%s preview=%s", formatted["id"], formatted["type"], formatted["question"][:80].replace("\n", " "))
        logger.info("job %d kept=%d", j, kept)
    write_jsonl(run_dir / "synth_raw.jsonl", raw_rows)
    write_jsonl(run_dir / "synth_parsed.jsonl", parsed_rows)

    logger.info("=== Stage 6: Answer refinement ===")
    refined_rows = []
    solv_rows = []
    for item in parsed_rows:
        if item["type"] == "Multiple-Choice":
            q_content = f"question: {item['question']}\n options: {item['options']}"
            prompt = fill(prompts["refine_mcq"], Question=q_content)
        else:
            prompt = fill(prompts["refine_essay"], Question=f"question: {item['question']}")
        raw = chat(
            client,
            prompt=prompt,
            name=f"refine:{item['id']}",
            model=config.model,
            temperature=config.refine_temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        try:
            payload = as_dict(extract_json(raw))
        except Exception:  # noqa: BLE001
            payload = {}
        updated = dict(item)
        solvable = True
        if item["type"] == "Multiple-Choice":
            options = payload.get("options", item["options"])
            answer_index = payload.get("answer_index", None)
            formatted = format_mcq({"question": item["question"], "options": options, "answer_index": answer_index})
            if not formatted:
                solvable = False
            else:
                updated.update(formatted)
        else:
            formatted = format_essay(
                {
                    "question": item["question"],
                    "solution": payload.get("solution", item.get("solution", "")),
                    "final_answer": payload.get("final_answer", ""),
                }
            )
            if not formatted:
                solvable = False
            else:
                updated.update(formatted)
        updated["refine_raw"] = raw
        solv_rows.append({"id": item["id"], "solvable": solvable})
        logger.info("refine %s solvable=%s", item["id"], solvable)
        if solvable:
            refined_rows.append(updated)
    write_jsonl(run_dir / "refined.jsonl", refined_rows)
    write_jsonl(run_dir / "solvability_decisions.jsonl", solv_rows)

    logger.info("=== Stage 7: Decontamination and format ===")
    bench_grams = set()
    for row in benchmark:
        bench_grams |= ngrams(row["text"], config.ngram)
    decisions = []
    final_rows = []
    for item in refined_rows:
        grams = ngrams(item["text"], config.ngram)
        overlap = bool(grams & bench_grams)
        max_sim = max((token_jaccard(item["text"], row["text"]) for row in benchmark), default=0.0)
        drop = overlap or max_sim >= config.sim_threshold
        decisions.append({"id": item["id"], "ngram_overlap": overlap, "max_sim": max_sim, "keep": not drop})
        logger.info("decontam %s overlap=%s sim=%.3f keep=%s", item["id"], overlap, max_sim, not drop)
        if drop:
            continue
        final_rows.append(
            {
                "id": item["id"],
                "type": item["type"],
                "question": item["question"],
                "answer": item.get("answer") or item.get("final_answer"),
                "text": item["text"],
                "discipline": item.get("discipline"),
                "level": item.get("level"),
                "synth_mode": item.get("synth_mode"),
                "role": item.get("role"),
                "seed_id": item.get("seed_id"),
                "model": config.model,
                "generated_at": now,
            }
        )
    if not final_rows and refined_rows:
        best = refined_rows[0]
        final_rows.append(
            {
                "id": best["id"],
                "type": best["type"],
                "question": best["question"],
                "answer": best.get("answer") or best.get("final_answer"),
                "text": best["text"],
                "discipline": best.get("discipline"),
                "level": best.get("level"),
                "synth_mode": best.get("synth_mode"),
                "role": best.get("role"),
                "seed_id": best.get("seed_id"),
                "model": config.model,
                "generated_at": now,
                "fallback": True,
            }
        )
        logger.info("decontam kept none; fallback %s", best["id"])
    write_jsonl(run_dir / "decontam_decisions.jsonl", decisions)
    write_jsonl(run_dir / "final.jsonl", final_rows)
    write_json(
        run_dir / "run_summary.json",
        {
            "seeds": len(seeds),
            "annotated": len(annotations),
            "upsampled": len(upsampled),
            "synth_parsed": len(parsed_rows),
            "refined": len(refined_rows),
            "final": len(final_rows),
            "model": config.model,
            "artifacts": [
                "loaded_seeds.jsonl",
                "benchmark.jsonl",
                "annotations.jsonl",
                "probe_results.jsonl",
                "probe_summary.json",
                "upsampled_seeds.jsonl",
                "synth_raw.jsonl",
                "synth_parsed.jsonl",
                "refined.jsonl",
                "solvability_decisions.jsonl",
                "decontam_decisions.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final_rows), run_dir)
    return 0 if final_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
