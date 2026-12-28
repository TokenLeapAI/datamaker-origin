#!/usr/bin/env python3
"""HSS-Synth: seed curation, instruction backtranslation, teacher-forced answers."""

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
from lib.filters import (
    english_heuristic,
    jaccard,
    ngrams,
    quality_heuristic,
    sample_sources,
    strip_crawl_artifacts,
    token_count,
)
from lib.io_utils import fill, load_jsonl, load_prompt, write_json, write_jsonl
from lib.parse import (
    HSS_DOMAINS,
    parse_domain,
    parse_instruction,
    parse_judge,
    parse_qa,
    parse_quality,
    parse_refined,
    sanitize_instruction,
)
from lib.quality import passes_seed, weighted_score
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


def ask(client, config, system: str, user: str, name: str, print_llm_io: bool) -> str:
    return chat(
        client,
        prompt=f"{system.strip()}\n\n{user.strip()}",
        name=name,
        model=config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        reasoning=config.reasoning,
        print_llm_io=print_llm_io,
    )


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
    root = config.project_root

    logger.info("=== Stage 1: Load and sample sources ===")
    loaded = load_jsonl(config.docs)
    write_jsonl(run_dir / "loaded_docs.jsonl", loaded)
    sampled, source_decisions = sample_sources(loaded, config.crawler_sample_rate, config.seed)
    write_jsonl(run_dir / "sampled_docs.jsonl", sampled)
    logger.info("stage 1 in=%d sampled=%d", len(loaded), len(sampled))

    logger.info("=== Stage 2: Heuristic filter and dedup ===")
    decisions = list(source_decisions)
    heuristic = []
    seen_grams: list[tuple[str, set]] = []
    for row in sampled:
        text = strip_crawl_artifacts(str(row.get("text") or ""))
        row = dict(row)
        row["text"] = text
        ntok = token_count(text)
        ok_lang, lang_score = english_heuristic(text)
        ok_qual, qual_reason = quality_heuristic(text)
        reason = "ok"
        keep = True
        if ntok < config.min_tokens or ntok > config.max_doc_tokens:
            keep, reason = False, f"length:{ntok}"
        elif not ok_lang:
            keep, reason = False, f"language:{lang_score:.2f}"
        elif not ok_qual:
            keep, reason = False, qual_reason
        else:
            grams = ngrams(text)
            for prev_id, prev_grams in seen_grams:
                sim = jaccard(grams, prev_grams)
                if sim >= config.near_dup_threshold:
                    keep, reason = False, f"near_dup:{prev_id}:{sim:.2f}"
                    break
            if keep:
                seen_grams.append((row["doc_id"], grams))
        decisions.append({"doc_id": row.get("doc_id"), "stage": "heuristic", "keep": keep, "reason": reason, "tokens": ntok})
        logger.info("heuristic %s keep=%s reason=%s tokens=%d", row.get("doc_id"), keep, reason, ntok)
        if keep:
            item = dict(row)
            item["token_count"] = ntok
            heuristic.append(item)
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)
    write_jsonl(run_dir / "heuristic_docs.jsonl", heuristic)
    logger.info("stage 2 out=%d", len(heuristic))

    logger.info("=== Stage 3: Domain classification ===")
    domain_sys = load_prompt(root, "en_hss_domain_filtering_sys.txt")
    domain_user = load_prompt(root, "en_hss_domain_filtering.txt")
    domain_rows, hss_docs = [], []
    for row in heuristic:
        raw = ask(client, config, domain_sys, fill(domain_user, text=row["text"]), f"domain_{row['doc_id']}", args.print_llm_io)
        try:
            domain, conf = parse_domain(raw)
        except Exception as exc:  # noqa: BLE001
            domain, conf = "None", 0
            logger.warning("domain parse failed %s: %s", row["doc_id"], exc)
        rec = {"doc_id": row["doc_id"], "domain": domain, "confidence": conf, "raw": raw}
        domain_rows.append(rec)
        logger.info("domain %s -> %s conf=%s", row["doc_id"], domain, conf)
        if domain in HSS_DOMAINS:
            item = dict(row)
            item["domain"] = domain
            hss_docs.append(item)
    write_jsonl(run_dir / "domain_labels.jsonl", domain_rows)
    write_jsonl(run_dir / "hss_docs.jsonl", hss_docs)
    logger.info("stage 3 hss=%d", len(hss_docs))

    logger.info("=== Stage 4: Quality rating and seed filter ===")
    q_sys = load_prompt(root, "en_hss_quality_rating_sys.txt")
    q_user = load_prompt(root, "en_hss_quality_rating_v3.txt")
    quality_rows, candidates = [], []
    for row in hss_docs:
        raw = ask(
            client,
            config,
            q_sys,
            fill(q_user, Domain=row["domain"], text=row["text"]),
            f"quality_{row['doc_id']}",
            args.print_llm_io,
        )
        try:
            quality = parse_quality(raw)
        except Exception as exc:  # noqa: BLE001
            quality = {}
            logger.warning("quality parse failed %s: %s", row["doc_id"], exc)
        score = weighted_score(quality) if quality else -1
        ok, reason = passes_seed(quality, config.min_weighted_score) if quality else (False, "parse")
        genre = str(quality.get("Genre") or "")
        quality_rows.append({"doc_id": row["doc_id"], "quality": quality, "weighted_score": score, "keep": ok, "reason": reason, "genre": genre})
        logger.info("quality %s score=%s keep=%s reason=%s genre=%s", row["doc_id"], score, ok, reason, genre)
        if ok:
            item = dict(row)
            item["quality"] = quality
            item["weighted_score"] = score
            item["genre"] = genre
            candidates.append(item)
    write_jsonl(run_dir / "quality_scores.jsonl", quality_rows)
    write_jsonl(run_dir / "seed_candidates.jsonl", candidates)
    logger.info("stage 4 seeds=%d", len(candidates))

    logger.info("=== Stage 5: Refine and judge ===")
    r_sys = load_prompt(root, "en_text_refinement_sys.txt")
    r_user = load_prompt(root, "en_text_refinement.txt")
    j_sys = load_prompt(root, "en_judge_refinement_sys.txt")
    j_user = load_prompt(root, "en_judge_refinement.txt")
    refined_rows, judge_rows, seeds = [], [], []
    for row in candidates:
        raw = ask(client, config, r_sys, fill(r_user, text=row["text"]), f"refine_{row['doc_id']}", args.print_llm_io)
        try:
            refined = parse_refined(raw)
        except Exception as exc:  # noqa: BLE001
            refined = row["text"]
            logger.warning("refine parse failed %s: %s; keeping original", row["doc_id"], exc)
        refined_rows.append({"doc_id": row["doc_id"], "refined_text": refined, "raw": raw})
        judge_raw = ask(
            client,
            config,
            j_sys,
            fill(j_user, text=row["text"], **{"refined text": refined}),
            f"judge_{row['doc_id']}",
            args.print_llm_io,
        )
        try:
            score, reason = parse_judge(judge_raw)
        except Exception as exc:  # noqa: BLE001
            score, reason = 0, str(exc)
            logger.warning("judge parse failed %s: %s", row["doc_id"], exc)
        keep = score >= config.judge_threshold
        judge_rows.append({"doc_id": row["doc_id"], "score": score, "reason": reason, "keep": keep})
        logger.info("judge %s score=%s keep=%s", row["doc_id"], score, keep)
        if keep:
            item = dict(row)
            item["seed_text"] = refined
            seeds.append(item)
    write_jsonl(run_dir / "refined_raw.jsonl", refined_rows)
    write_jsonl(run_dir / "judge_scores.jsonl", judge_rows)
    write_jsonl(run_dir / "seed_docs.jsonl", seeds)
    logger.info("stage 5 seeds=%d", len(seeds))

    logger.info("=== Stage 6: Instruction backtranslation and QA check ===")
    i_sys = load_prompt(root, "en_instruct_inversion_sys.txt")
    i_user = load_prompt(root, "en_instruct_inversion.txt")
    qa_sys = load_prompt(root, "en_QA_consistency_sys.txt")
    qa_user = load_prompt(root, "en_QA_consistency_v3.txt")
    rev_tmpl = load_prompt(root, "en_reverse_answer.txt")
    instructions, reverse_answers, qa_rows, aligned = [], [], [], []
    for row in seeds:
        seed_text = row["seed_text"]
        raw = ask(
            client,
            config,
            i_sys,
            fill(
                i_user,
                domain=row["domain"],
                genre=row.get("genre") or "essay",
                token_len=token_count(seed_text),
                char_len=len(seed_text),
                text=seed_text,
            ),
            f"invert_{row['doc_id']}",
            args.print_llm_io,
        )
        try:
            instruction, persona = parse_instruction(raw)
        except Exception as exc:  # noqa: BLE001
            logger.warning("instruction parse failed %s: %s", row["doc_id"], exc)
            continue
        cleaned = sanitize_instruction(instruction)
        if cleaned != instruction:
            logger.info("sanitized source references in instruction %s", row["doc_id"])
            instruction = cleaned
        instructions.append({"doc_id": row["doc_id"], "instruction": instruction, "persona": persona, "raw": raw})
        reverse = ""
        score, reason, keep = 0, "", False
        for attempt in range(1, 3):
            reverse = ask(
                client,
                config,
                "You are a careful writer. Use only facts stated in the instruction.",
                fill(rev_tmpl, persona=persona, instruction=instruction),
                f"reverse_{row['doc_id']}_{attempt}",
                args.print_llm_io,
            )
            reverse_answers.append({"doc_id": row["doc_id"], "attempt": attempt, "reverse_text": reverse})
            qa_raw = ask(
                client,
                config,
                qa_sys,
                fill(qa_user, reverse_instructions=f"{persona}\n{instruction}", text=seed_text, generated_text=reverse),
                f"qa_{row['doc_id']}_{attempt}",
                args.print_llm_io,
            )
            try:
                score, reason = parse_qa(qa_raw)
            except Exception as exc:  # noqa: BLE001
                score, reason = 0, str(exc)
            keep = score == 1
            logger.info("qa %s attempt=%d score=%s keep=%s", row["doc_id"], attempt, score, keep)
            if keep:
                break
        qa_rows.append({"doc_id": row["doc_id"], "score": score, "reason": reason, "keep": keep})
        if keep:
            item = dict(row)
            item["instruction"] = instruction
            item["persona"] = persona
            item["reverse_text"] = reverse
            aligned.append(item)
    write_jsonl(run_dir / "instructions.jsonl", instructions)
    write_jsonl(run_dir / "reverse_answers.jsonl", reverse_answers)
    write_jsonl(run_dir / "qa_checks.jsonl", qa_rows)
    write_jsonl(run_dir / "aligned_pairs.jsonl", aligned)
    logger.info("stage 6 aligned=%d", len(aligned))

    logger.info("=== Stage 7: Teacher-forced answering ===")
    t_user = load_prompt(root, "en_teacher_forced_answering.txt")
    final_rows = []
    now = datetime.now(timezone.utc).isoformat()
    for row in aligned:
        prompt = f"{row['persona']}\n{row['instruction']}".strip()
        response = ask(
            client,
            config,
            "You write faithful humanities and social science documents.",
            fill(t_user, **{"Reverse Instruction": prompt, "original document": row["seed_text"]}),
            f"teacher_{row['doc_id']}",
            args.print_llm_io,
        )
        final_rows.append(
            {
                "doc_id": row["doc_id"],
                "domain": row["domain"],
                "genre": row.get("genre"),
                "instruction": row["instruction"],
                "persona": row["persona"],
                "prompt": prompt,
                "response": response,
                "seed_text": row["seed_text"],
                "model": config.model,
                "generated_at": now,
            }
        )
        logger.info("teacher %s response_chars=%d", row["doc_id"], len(response))
    write_jsonl(run_dir / "final.jsonl", final_rows)
    summary = {
        "loaded": len(loaded),
        "sampled": len(sampled),
        "heuristic": len(heuristic),
        "hss": len(hss_docs),
        "seed_candidates": len(candidates),
        "seeds": len(seeds),
        "aligned": len(aligned),
        "final": len(final_rows),
        "model": config.model,
        "artifacts": [
            "loaded_docs.jsonl",
            "sampled_docs.jsonl",
            "filter_decisions.jsonl",
            "heuristic_docs.jsonl",
            "domain_labels.jsonl",
            "hss_docs.jsonl",
            "quality_scores.jsonl",
            "seed_candidates.jsonl",
            "refined_raw.jsonl",
            "judge_scores.jsonl",
            "seed_docs.jsonl",
            "instructions.jsonl",
            "reverse_answers.jsonl",
            "qa_checks.jsonl",
            "aligned_pairs.jsonl",
            "final.jsonl",
            "run_summary.json",
            "run.log",
        ],
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("done final=%d run_dir=%s", len(final_rows), run_dir)
    return 0 if final_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
