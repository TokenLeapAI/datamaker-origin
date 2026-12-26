#!/usr/bin/env python3
"""EDUMATH: standards-aligned MWP curation and synthesis."""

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
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.parse import mac_from_judge, normalize_question, parse_mwp, parse_solution_block, parse_yes_no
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


def format_examples(rows: list[dict]) -> str:
    chunks = []
    for row in rows:
        chunks.append(
            f"Grade: {row['grade']}\n\n"
            f"Math Topic(s): \n{row['math_topic']}\n\n"
            f"Question: {row['question']}\n\n"
            f"Solution:\n{row['solution']}"
        )
    return "\n\n".join(chunks)


def pick_fewshot(seeds: list[dict], target: dict, k: int, rng: random.Random) -> list[dict]:
    same_std = [s for s in seeds if s.get("standard") == target.get("standard")]
    same_grade = [s for s in seeds if s.get("grade") == target.get("grade")]
    pool = same_std or same_grade or seeds
    usable = [s for s in pool if (s.get("solution") or "").strip()]
    if len(usable) < k:
        extra = [s for s in seeds if s not in usable and (s.get("solution") or "").strip()]
        usable = usable + extra
    if len(usable) <= k:
        return usable
    return rng.sample(usable, k)


def generate_mwp(
    client,
    config,
    *,
    tmpl: str,
    examples: str,
    target: dict,
    interest: str,
    seen: set[str],
    print_llm_io: bool,
    name_prefix: str,
    extra: str = "",
) -> dict:
    interest_clause = f" about {interest}" if interest else ""
    last = {"raw": "", "parsed": None, "reason": "unparsed"}
    for attempt in range(1, config.max_gen_attempts + 1):
        prompt = fill(
            tmpl,
            examples=examples,
            interest_clause=interest_clause,
            grade=target["grade"],
            math_topic=target["math_topic"],
        )
        if extra:
            prompt += "\n" + extra
        raw = chat(
            client,
            prompt=prompt,
            name=f"{name_prefix}_{attempt}",
            model=config.model,
            temperature=config.gen_temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=print_llm_io,
        )
        parsed = parse_mwp(raw)
        if not parsed:
            last = {"raw": raw, "parsed": None, "reason": "format"}
            logger.warning("%s attempt %d format fail", name_prefix, attempt)
            continue
        key = normalize_question(parsed["question"])
        if key in seen:
            last = {"raw": raw, "parsed": parsed, "reason": "duplicate"}
            logger.warning("%s attempt %d duplicate", name_prefix, attempt)
            continue
        return {"raw": raw, "parsed": parsed, "reason": "ok", "attempt": attempt}
    last["attempt"] = config.max_gen_attempts
    return last


def judge_mac(client, config, tmpl, row, print_llm_io, name) -> dict:
    prompt = fill(
        tmpl,
        grade=row["grade"],
        math_topic=row["math_topic"],
        question=row["question"],
        solution=row["solution"],
    )
    raw = ""
    mac, flags = False, {"mac": False, "reason": "unparsed"}
    for attempt in range(1, 3):
        raw = chat(
            client,
            prompt=prompt,
            name=f"{name}_{attempt}",
            model=config.model,
            temperature=config.judge_temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=print_llm_io,
        )
        mac, flags = mac_from_judge(raw)
        if parse_yes_no(raw) is not None:
            break
        logger.warning("%s parse fail attempt %d", name, attempt)
    return {"id": row["id"], "mac": mac, "raw": raw, **flags}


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
    now = datetime.now(timezone.utc).isoformat()

    sol_tmpl = load_text_prompt(config.project_root, "generate_solution")
    sol_q_tmpl = load_text_prompt(config.project_root, "judge_solution")
    rewrite_tmpl = load_text_prompt(config.project_root, "rewrite_solution")
    std_tmpl = load_text_prompt(config.project_root, "check_standard")
    gen_tmpl = load_text_prompt(config.project_root, "generate")
    judge_tmpl = load_text_prompt(config.project_root, "judge")

    logger.info("=== Stage 1: Load seeds, ASDIV, targets ===")
    seeds = load_jsonl(config.seeds)
    asdiv = load_jsonl(config.asdiv)
    targets = load_jsonl(config.targets)
    write_jsonl(run_dir / "loaded_seeds.jsonl", seeds)
    write_jsonl(run_dir / "loaded_asdiv.jsonl", asdiv)
    write_jsonl(run_dir / "loaded_targets.jsonl", targets)
    logger.info("seeds=%d asdiv=%d targets=%d", len(seeds), len(asdiv), len(targets))

    logger.info("=== Stage 2: ASDIV readable CoT solutions ===")
    seed_examples = format_examples([s for s in seeds if (s.get("solution") or "").strip()][: config.fewshot_k])
    solved = []
    for row in asdiv:
        item = dict(row)
        if (item.get("solution") or "").strip():
            item["solution_source"] = "provided"
            solved.append(item)
            logger.info("asdiv %s already has solution", item["id"])
            continue
        prompt = fill(sol_tmpl, examples=seed_examples, question=item["question"])
        raw = chat(
            client,
            prompt=prompt,
            name=f"asdiv_sol_{item['id']}",
            model=config.model,
            temperature=config.judge_temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        solution = parse_solution_block(raw)
        item["solution_raw"] = raw
        if solution:
            item["solution"] = solution
            item["solution_source"] = "generated"
            logger.info("asdiv %s generated solution", item["id"])
        else:
            item["solution"] = ""
            item["solution_source"] = "failed"
            logger.warning("asdiv %s solution parse fail", item["id"])
        solved.append(item)
    write_jsonl(run_dir / "asdiv_solutions.jsonl", solved)

    logger.info("=== Stage 3: Solution quality + rewrite ===")
    quality_rows = []
    curated = []
    for item in solved:
        if not (item.get("solution") or "").strip():
            quality_rows.append({"id": item["id"], "ok": False, "reason": "missing_solution"})
            logger.warning("drop asdiv %s missing solution", item["id"])
            continue
        prompt = fill(
            sol_q_tmpl,
            grade=item["grade"],
            math_topic=item["math_topic"],
            question=item["question"],
            solution=item["solution"],
        )
        raw = chat(
            client,
            prompt=prompt,
            name=f"solq_{item['id']}",
            model=config.model,
            temperature=config.judge_temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        ok = parse_yes_no(raw)
        rec = {"id": item["id"], "ok": bool(ok), "raw": raw}
        out = dict(item)
        if ok is False:
            rewrite_prompt = fill(
                rewrite_tmpl,
                grade=item["grade"],
                math_topic=item["math_topic"],
                question=item["question"],
                solution=item["solution"],
                reason=raw,
            )
            rewrite_raw = chat(
                client,
                prompt=rewrite_prompt,
                name=f"rewrite_{item['id']}",
                model=config.model,
                temperature=config.judge_temperature,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            rewritten = parse_solution_block(rewrite_raw)
            rec["rewrite_raw"] = rewrite_raw
            rec["rewritten"] = bool(rewritten)
            if rewritten:
                out["solution"] = rewritten
                out["solution_source"] = "rewritten"
                rec["ok"] = True
                logger.info("rewrote solution %s", item["id"])
            else:
                logger.warning("rewrite parse fail %s", item["id"])
        quality_rows.append(rec)
        if rec["ok"]:
            curated.append(out)
            logger.info("solution kept %s", item["id"])
        else:
            logger.info("solution dropped %s", item["id"])
    write_jsonl(run_dir / "solution_quality.jsonl", quality_rows)
    write_jsonl(run_dir / "asdiv_curated.jsonl", curated)

    logger.info("=== Stage 4: Standards check ===")
    checks = []
    labeled = []
    for item in curated:
        prompt = fill(
            std_tmpl,
            standard=item.get("standard", ""),
            math_topic=item["math_topic"],
            question=item["question"],
            solution=item["solution"],
        )
        raw = chat(
            client,
            prompt=prompt,
            name=f"std_{item['id']}",
            model=config.model,
            temperature=config.judge_temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        ok = parse_yes_no(raw)
        checks.append({"id": item["id"], "ok": bool(ok), "raw": raw})
        if ok:
            labeled.append(item)
            logger.info("standard keep %s", item["id"])
        else:
            logger.info("standard drop %s", item["id"])
    write_jsonl(run_dir / "standard_checks.jsonl", checks)

    fewshot_pool = list(seeds)
    seen = {normalize_question(s["question"]) for s in seeds}

    logger.info("=== Stage 5: Few-shot MWP generation ===")
    generated = []
    format_kept = []
    format_dropped = []
    for target in targets:
        examples = format_examples(pick_fewshot(fewshot_pool, target, config.fewshot_k, rng))
        result = generate_mwp(
            client,
            config,
            tmpl=gen_tmpl,
            examples=examples,
            target=target,
            interest="",
            seen=seen,
            print_llm_io=args.print_llm_io,
            name_prefix=f"gen_{target['id']}",
        )
        rec = {
            "id": target["id"],
            "grade": target["grade"],
            "standard": target.get("standard", ""),
            "math_topic": target["math_topic"],
            "raw": result["raw"],
            "reason": result["reason"],
            "attempt": result.get("attempt"),
        }
        generated.append(rec)
        if result["reason"] == "ok" and result["parsed"]:
            rec.update(result["parsed"])
            format_kept.append(rec)
            seen.add(normalize_question(result["parsed"]["question"]))
            logger.info("generated %s q=%s", target["id"], result["parsed"]["question"][:80])
        else:
            if result["parsed"]:
                rec.update(result["parsed"])
            format_dropped.append(rec)
            logger.info("generation drop %s reason=%s", target["id"], result["reason"])
    write_jsonl(run_dir / "generated_raw.jsonl", generated)
    write_jsonl(run_dir / "format_kept.jsonl", format_kept)
    write_jsonl(run_dir / "format_dropped.jsonl", format_dropped)

    logger.info("=== Stage 6: Dedup ===")
    seed_qs = {normalize_question(s["question"]) for s in seeds}
    dedup_kept, dedup_dropped = [], []
    local_seen = set(seed_qs)
    for rec in format_kept:
        key = normalize_question(rec["question"])
        if key in local_seen:
            dedup_dropped.append({**rec, "drop_reason": "duplicate"})
            logger.info("dedup drop %s", rec["id"])
        else:
            local_seen.add(key)
            dedup_kept.append(rec)
    write_jsonl(run_dir / "dedup_kept.jsonl", dedup_kept)
    write_jsonl(run_dir / "dedup_dropped.jsonl", dedup_dropped)
    logger.info("dedup kept=%d dropped=%d", len(dedup_kept), len(dedup_dropped))

    logger.info("=== Stage 7: MaC judging ===")
    judge_rows = []
    mac_kept = []
    for rec in dedup_kept:
        verdict = judge_mac(client, config, judge_tmpl, rec, args.print_llm_io, f"mac_{rec['id']}")
        judge_rows.append(verdict)
        if verdict["mac"]:
            mac_kept.append(rec)
            logger.info("MaC keep %s", rec["id"])
            continue
        logger.info("MaC drop %s; retry generation", rec["id"])
        examples = format_examples(pick_fewshot(fewshot_pool, rec, config.fewshot_k, rng))
        retry = generate_mwp(
            client,
            config,
            tmpl=gen_tmpl,
            examples=examples,
            target=rec,
            interest="",
            seen=local_seen,
            print_llm_io=args.print_llm_io,
            name_prefix=f"regen_{rec['id']}",
            extra="Previous sample failed quality review: " + verdict.get("reason", "")[:240],
        )
        if retry["reason"] == "ok" and retry["parsed"]:
            rec2 = {**rec, **retry["parsed"], "retry": True}
            local_seen.add(normalize_question(rec2["question"]))
            verdict2 = judge_mac(client, config, judge_tmpl, rec2, args.print_llm_io, f"mac_retry_{rec['id']}")
            judge_rows.append(verdict2)
            if verdict2["mac"]:
                mac_kept.append(rec2)
                logger.info("MaC keep retry %s", rec["id"])
            else:
                logger.info("MaC drop retry %s", rec["id"])
        else:
            logger.info("regen drop %s reason=%s", rec["id"], retry["reason"])
    write_jsonl(run_dir / "judge_scores.jsonl", judge_rows)

    logger.info("=== Stage 8: Interest customization ===")
    interest_raw = []
    if config.interest and targets:
        target = targets[0]
        examples = format_examples(pick_fewshot(fewshot_pool, target, config.fewshot_k, rng))
        result = generate_mwp(
            client,
            config,
            tmpl=gen_tmpl,
            examples=examples,
            target=target,
            interest=config.interest,
            seen=local_seen,
            print_llm_io=args.print_llm_io,
            name_prefix="gen_interest",
        )
        rec = {
            "id": f"{target['id']}_interest",
            "grade": target["grade"],
            "standard": target.get("standard", ""),
            "math_topic": target["math_topic"],
            "interest": config.interest,
            "raw": result["raw"],
            "reason": result["reason"],
        }
        if result["parsed"]:
            rec.update(result["parsed"])
        interest_raw.append(rec)
        if result["reason"] == "ok" and result["parsed"]:
            verdict = judge_mac(client, config, judge_tmpl, rec, args.print_llm_io, "mac_interest")
            judge_rows.append(verdict)
            rec["mac"] = verdict["mac"]
            if verdict["mac"]:
                mac_kept.append(rec)
                logger.info("interest MaC keep")
            else:
                logger.info("interest MaC drop; retry generation")
                retry = generate_mwp(
                    client,
                    config,
                    tmpl=gen_tmpl,
                    examples=examples,
                    target=target,
                    interest=config.interest,
                    seen=local_seen,
                    print_llm_io=args.print_llm_io,
                    name_prefix="regen_interest",
                    extra="Previous sample failed quality review: " + verdict.get("reason", "")[:240],
                )
                rec2 = {
                    "id": f"{target['id']}_interest",
                    "grade": target["grade"],
                    "standard": target.get("standard", ""),
                    "math_topic": target["math_topic"],
                    "interest": config.interest,
                    "raw": retry["raw"],
                    "reason": retry["reason"],
                    "retry": True,
                }
                if retry["parsed"]:
                    rec2.update(retry["parsed"])
                interest_raw.append(rec2)
                if retry["reason"] == "ok" and retry["parsed"]:
                    verdict2 = judge_mac(client, config, judge_tmpl, rec2, args.print_llm_io, "mac_interest_retry")
                    judge_rows.append(verdict2)
                    rec2["mac"] = verdict2["mac"]
                    if verdict2["mac"]:
                        mac_kept.append(rec2)
                        logger.info("interest MaC keep retry")
                    else:
                        logger.info("interest MaC drop retry")
        else:
            logger.info("interest drop reason=%s", result["reason"])
    else:
        logger.info("interest skipped")
    write_jsonl(run_dir / "interest_raw.jsonl", interest_raw)
    write_jsonl(run_dir / "judge_scores.jsonl", judge_rows)

    logger.info("=== Stage 9: Assemble STEM-style final ===")
    final = []
    for item in labeled:
        final.append(
            {
                "id": item["id"],
                "source": "asdiv",
                "grade": item["grade"],
                "standard": item.get("standard", ""),
                "math_topic": item["math_topic"],
                "question": item["question"],
                "solution": item["solution"],
                "mac": True,
                "model": config.model,
                "generated_at": now,
            }
        )
    for rec in mac_kept:
        final.append(
            {
                "id": rec["id"],
                "source": "synthetic",
                "grade": rec["grade"],
                "standard": rec.get("standard", ""),
                "math_topic": rec["math_topic"],
                "question": rec["question"],
                "solution": rec["solution"],
                "mac": True,
                "interest": rec.get("interest", ""),
                "model": config.model,
                "generated_at": now,
            }
        )
    write_jsonl(run_dir / "final.jsonl", final)
    summary = {
        "n_seeds": len(seeds),
        "n_asdiv": len(asdiv),
        "n_asdiv_labeled": len(labeled),
        "n_generated": len(format_kept),
        "n_mac": len(mac_kept),
        "n_final": len(final),
        "model": config.model,
        "interest": config.interest,
        "artifacts": [
            "loaded_seeds.jsonl",
            "loaded_asdiv.jsonl",
            "loaded_targets.jsonl",
            "asdiv_solutions.jsonl",
            "solution_quality.jsonl",
            "asdiv_curated.jsonl",
            "standard_checks.jsonl",
            "generated_raw.jsonl",
            "format_kept.jsonl",
            "format_dropped.jsonl",
            "dedup_kept.jsonl",
            "dedup_dropped.jsonl",
            "judge_scores.jsonl",
            "interest_raw.jsonl",
            "final.jsonl",
        ],
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("=== Done: final=%d run_dir=%s ===", len(final), run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
