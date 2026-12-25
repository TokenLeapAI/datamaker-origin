#!/usr/bin/env python3
"""LinkSyn: KP-graph multi-seed QA synthesis."""

from __future__ import annotations

import argparse
import json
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
from lib.consolidate import cooccurrence_groups, edit_distance_groups
from lib.graph import KPGraph, pick_seed, sample_start, sample_weighted_label, walk
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.parse import (
    contains_invalid_patterns,
    extract_json,
    has_repetition,
    ngrams,
    parse_canonical_kp,
    parse_difficulty,
    parse_discipline,
    parse_kp_list,
    parse_markdown_questions,
    token_cosine,
)
from common_lib.llm import make_client

logger = logging.getLogger(__name__)

DISCIPLINES = [
    "Mathematics", "Computer Science and Technology", "Clinical Medicine", "Chemistry",
    "Economics", "Information Science and Systems Science", "Physics", "Biology", "Law",
    "Philosophy", "Sociology", "Literature", "Psychology", "Statistics", "History",
    "Power and Electrical Engineering", "Earth Science", "Management Science",
    "Electronics and Communication Technology", "Linguistics",
    "Preventive Medicine and Public Health", "Political Science", "Education Science",
    "Aerospace Science and Technology", "Astronomy", "Materials Science", "Mechanics",
    "Sports Science", "Ethnology and Cultural Studies", "Basic Medicine",
    "Environmental Science and Resource Science", "Journalism and Communication",
    "Religious Studies", "Engineering and Technology Related to Information and Systems Science",
    "Food Science and Technology", "Engineering and Technology", "Art Studies",
    "Mechanical Engineering", "Traditional Chinese Medicine and Chinese Materia Medica",
    "Pharmacy", "Civil and Architectural Engineering", "Chemical Engineering",
    "Nuclear Science and Technology", "Marxism", "Agronomy", "Energy Science and Technology",
    "Transportation Engineering", "Military Science", "Safety Science and Technology",
    "Animal Husbandry and Veterinary Science", "Archaeology",
    "Engineering and Technology Related to Product Applications",
    "Library, Information and Documentation Science", "Geomatics Science and Technology",
    "Aquaculture Science", "Metallurgical Engineering Technology", "Hydraulic Engineering",
    "Military Medicine and Special Medicine", "Textile Science and Technology",
    "Mining Engineering Technology", "Forestry",
    "Engineering and Technology Related to Natural Sciences",
]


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


def seed_text(seed: dict) -> str:
    parts = [seed.get("question", "")]
    if seed.get("answer"):
        parts.append("Answer: " + str(seed["answer"]))
    return "\n".join(p for p in parts if p)


def apply_mapping(seeds: list[dict], mapping: dict[str, str]) -> None:
    for seed in seeds:
        mapped = []
        seen = set()
        for kp in seed.get("kp") or []:
            name = mapping.get(kp, kp)
            if name.lower() not in seen:
                seen.add(name.lower())
                mapped.append(name)
        seed["kp"] = mapped[:3]


def rename_clusters(client, config, args, clusters: list[list[str]], tag: str) -> dict[str, str]:
    mapping = {}
    tmpl = load_text_prompt(config.project_root, "merge_kp")
    for i, cluster in enumerate(clusters):
        if len(cluster) == 1:
            mapping[cluster[0]] = cluster[0]
            continue
        fallback = sorted(cluster, key=lambda s: (len(s), s))[0]
        raw = chat(
            client,
            prompt=fill(tmpl, **{"KP List": json.dumps(cluster, ensure_ascii=False)}),
            name=f"merge_{tag}_{i}",
            model=config.model,
            temperature=0.0,
            max_tokens=128,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        canon = parse_canonical_kp(raw, fallback)
        logger.info("merge %s cluster=%s -> %s", tag, cluster, canon)
        for kp in cluster:
            mapping[kp] = canon
    return mapping


def parse_synth(raw: str, question_format: str) -> list[dict]:
    data = extract_json(raw)
    if isinstance(data, dict):
        data = data.get("questions") or data.get("items") or [data]
    if not isinstance(data, list):
        data = parse_markdown_questions(raw) if question_format != "multiple_choice" else []
    out = []
    for item in data:
        if not isinstance(item, dict) or not str(item.get("question") or "").strip():
            continue
        question = str(item["question"]).strip()
        if question_format == "multiple_choice":
            options = item.get("options") or []
            try:
                idx = int(item.get("answer_index"))
            except (TypeError, ValueError):
                continue
            if not isinstance(options, list) or idx < 0 or idx >= len(options):
                continue
            labeled = []
            for i, opt in enumerate(options):
                text = str(opt).strip()
                prefix = f"{chr(65 + i)}. "
                if text.startswith(prefix):
                    text = text[len(prefix) :]
                labeled.append(prefix + text)
            rec = {"type": "Multiple-Choice", "question": question, "options": labeled, "answer_index": idx}
            blob = question + "\n" + " ".join(labeled)
        else:
            solution = item.get("solution") or ""
            if isinstance(solution, list):
                solution = "\n".join(str(x) for x in solution)
            final = item.get("final_answer") or item.get("answer") or ""
            if not str(final).strip():
                continue
            rec = {
                "type": "Essay-Question",
                "question": question,
                "solution": str(solution),
                "final_answer": str(final),
            }
            blob = question + "\n" + str(final)
        if len(blob) < 5 or contains_invalid_patterns(blob) or has_repetition(blob):
            continue
        out.append(rec)
    return out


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
    rng = random.Random(config.random_seed)
    client = make_client()
    generated_at = datetime.now(timezone.utc).isoformat()

    logger.info("=== Stage 1: Load seeds ===")
    seeds = load_jsonl(config.seeds)
    write_jsonl(run_dir / "loaded_seeds.jsonl", seeds)
    logger.info("loaded seeds=%d", len(seeds))

    logger.info("=== Stage 2: Annotate KP / discipline / difficulty ===")
    kp_tmpl = load_text_prompt(config.project_root, "knowledge")
    disc_tmpl = load_text_prompt(config.project_root, "discipline")
    diff_tmpl = load_text_prompt(config.project_root, "difficulty")
    disc_list = ", ".join(DISCIPLINES)
    annotated = []
    for seed in seeds:
        text = seed_text(seed)
        kp_raw = chat(
            client,
            prompt=fill(kp_tmpl, **{"Discipline List": disc_list, "Seed Data": text}),
            name=f"kp_{seed['id']}",
            model=config.model,
            temperature=0.0,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        disc_raw = chat(
            client,
            prompt=fill(disc_tmpl, **{"Discipline List": disc_list, "Seed Data": text}),
            name=f"disc_{seed['id']}",
            model=config.model,
            temperature=0.0,
            max_tokens=512,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        diff_raw = chat(
            client,
            prompt=fill(diff_tmpl, **{"Seed Data": text}),
            name=f"diff_{seed['id']}",
            model=config.model,
            temperature=0.0,
            max_tokens=512,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        kps = parse_kp_list(kp_raw) or ["general knowledge"]
        primary, secondary = parse_discipline(disc_raw)
        label = parse_difficulty(diff_raw)
        rec = {
            **seed,
            "text": text,
            "kp": kps,
            "primary_discipline": primary,
            "secondary_discipline": secondary,
            "H_label": label,
        }
        annotated.append(rec)
        logger.info("annotated %s kp=%s disc=%s diff=%s", seed["id"], kps, primary, label)
    write_jsonl(run_dir / "annotated_seeds.jsonl", annotated)

    logger.info("=== Stage 3: KP consolidation ===")
    all_kps = [kp for seed in annotated for kp in seed["kp"]]
    edit_clusters = edit_distance_groups(all_kps)
    edit_map = rename_clusters(client, config, args, [c for c in edit_clusters if len(c) > 1], "edit")
    apply_mapping(annotated, edit_map)
    co_clusters = cooccurrence_groups([s["kp"] for s in annotated], config.kp_cosine)
    co_map = rename_clusters(client, config, args, [c for c in co_clusters if len(c) > 1], "cooc")
    apply_mapping(annotated, co_map)
    write_json(run_dir / "kp_consolidation.json", {"edit_clusters": edit_clusters, "cooccurrence_clusters": co_clusters, "edit_map": edit_map, "co_map": co_map})
    write_jsonl(run_dir / "consolidated_seeds.jsonl", annotated)
    logger.info("consolidated unique_kp=%d", len({kp for s in annotated for kp in s["kp"]}))

    logger.info("=== Stage 4: Build KP graph ===")
    graph = KPGraph()
    for seed in annotated:
        graph.add_seed(seed)
    write_json(run_dir / "kp_graph.json", graph.to_dict())
    logger.info("graph nodes=%d edges=%d", len(graph.phi), graph.to_dict()["n_edges"])

    logger.info("=== Stage 5: Hybrid path sampling ===")
    n_cov = int(round(config.num_paths * config.mix_lambda))
    n_pop = max(0, config.num_paths - n_cov)
    if config.num_paths == 1:
        n_cov, n_pop = 1, 0
    elif n_cov == 0:
        n_cov = 1
        n_pop = max(0, config.num_paths - 1)
    paths = []
    for policy, count in (("coverage", n_cov), ("popularity", n_pop)):
        attempts = 0
        got = 0
        while got < count and attempts < count * 8:
            attempts += 1
            discipline = sample_weighted_label(rng, config.discipline_dist)
            difficulty = sample_weighted_label(rng, config.difficulty_dist)
            start = sample_start(graph, rng, policy, discipline, difficulty)
            if not start:
                continue
            path = walk(graph, rng, start, config.walk_length, policy)
            if not path:
                path = walk(graph, rng, start, 1, policy)
                logger.info("walk fallback length=1 policy=%s start=%s path=%s", policy, start, path)
            if not path:
                logger.info("walk fail policy=%s start=%s", policy, start)
                continue
            rec = {
                "path_id": f"{policy}-{got+1}",
                "policy": policy,
                "path": path,
                "target_discipline": discipline,
                "target_difficulty": difficulty,
            }
            paths.append(rec)
            got += 1
            logger.info("path %s %s", rec["path_id"], path)
    write_jsonl(run_dir / "sampled_paths.jsonl", paths)
    logger.info("sampled paths=%d", len(paths))

    logger.info("=== Stage 6: Attribute-guided instance sampling ===")
    groups = []
    for path in paths:
        used: set[str] = set()
        chosen = []
        ok = True
        for kp in path["path"]:
            seed = pick_seed(graph, kp, path["target_discipline"], path["target_difficulty"], used)
            if not seed:
                ok = False
                break
            used.add(seed["id"])
            chosen.append(seed)
        if not ok or not chosen:
            logger.info("instance sample failed for %s", path["path_id"])
            continue
        rec = {**path, "seeds": chosen, "seed_ids": [s["id"] for s in chosen]}
        groups.append(rec)
        logger.info("group %s seeds=%s", path["path_id"], rec["seed_ids"])
    write_jsonl(run_dir / "seed_groups.jsonl", [{k: v for k, v in g.items() if k != "seeds"} | {"seed_ids": g["seed_ids"]} for g in groups])

    logger.info("=== Stage 7: Diffusion synthesis ===")
    fmt = config.question_format
    synth_name = "synth_mcq" if fmt == "multiple_choice" else "synth_essay"
    synth_tmpl = load_text_prompt(config.project_root, synth_name)
    raw_rows = []
    for group in groups:
        refs = []
        for seed in group["seeds"]:
            refs.append(json.dumps({"question": seed.get("question"), "answer": seed.get("answer")}, ensure_ascii=False))
        prompt = fill(
            synth_tmpl,
            Role_Assigner=config.education_level,
            ref_num=len(group["seeds"]),
            gen_num=config.gen_num,
            candidate_num=config.gen_num,
            sequence_question_str=",\n".join(refs),
        )
        raw = chat(
            client,
            prompt=prompt,
            name=f"synth_{group['path_id']}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        parsed = parse_synth(raw, fmt)
        if not parsed:
            logger.info("synth %s parse miss; retrying JSON-only", group["path_id"])
            raw = chat(
                client,
                prompt=prompt + "\nOutput only a JSON array. No other text.",
                name=f"synth_retry_{group['path_id']}",
                model=config.model,
                temperature=0.0,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            parsed = parse_synth(raw, fmt)
        logger.info("synth %s parsed=%d", group["path_id"], len(parsed))
        for i, item in enumerate(parsed, start=1):
            raw_rows.append({
                "id": f"{group['path_id']}-{i}",
                **item,
                "level": group["target_difficulty"],
                "path": group["path"],
                "seed_ids": group["seed_ids"],
                "policy": group["policy"],
            })
    write_jsonl(run_dir / "synth_raw.jsonl", raw_rows)

    logger.info("=== Stage 8: Answer refinement ===")
    refine_name = "refine_mcq" if fmt == "multiple_choice" else "refine_essay"
    refine_tmpl = load_text_prompt(config.project_root, refine_name)
    refined = []
    for row in raw_rows:
        if row["type"] == "Multiple-Choice":
            q_in = f"question: {row['question']}\n options: {row.get('options')}"
        else:
            q_in = f"question: {row['question']}"
        raw = chat(
            client,
            prompt=fill(refine_tmpl, Question=q_in),
            name=f"refine_{row['id']}",
            model=config.model,
            temperature=0.1,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        data = extract_json(raw)
        rec = dict(row)
        if isinstance(data, dict):
            if row["type"] == "Multiple-Choice":
                if isinstance(data.get("options"), list):
                    rec["options"] = data["options"]
                if "answer_index" in data:
                    try:
                        rec["answer_index"] = int(data["answer_index"])
                    except (TypeError, ValueError):
                        pass
            else:
                if data.get("solution"):
                    rec["solution"] = data["solution"]
                if data.get("final_answer"):
                    rec["final_answer"] = data["final_answer"]
            rec["refine_ok"] = True
        else:
            rec["refine_ok"] = False
            logger.info("refine parse fail %s", row["id"])
        refined.append(rec)
    write_jsonl(run_dir / "synth_refined.jsonl", refined)

    logger.info("=== Stage 9: Quality filter + decontamination ===")
    bench = load_jsonl(config.eval_bench) if config.eval_bench.exists() else []
    bench_grams = set()
    bench_texts = []
    for item in bench:
        text = " ".join(str(item.get(k, "")) for k in ("question", "answer", "final_answer"))
        bench_texts.append(text)
        bench_grams |= ngrams(text, 10)
    decisions = []
    final = []
    for row in refined:
        qtext = row.get("question", "")
        blob = qtext + " " + str(row.get("final_answer") or row.get("options") or "")
        reason = None
        if contains_invalid_patterns(blob) or has_repetition(blob):
            reason = "quality"
        elif ngrams(blob, 10) & bench_grams:
            reason = "10gram"
        else:
            for bt in bench_texts:
                if token_cosine(blob, bt) >= config.decontam_cosine:
                    reason = "semantic"
                    break
        keep = reason is None
        decisions.append({"id": row["id"], "keep": keep, "reason": reason})
        if keep:
            rec = {k: v for k, v in row.items() if k != "refine_ok"}
            rec["model"] = config.model
            rec["generated_at"] = generated_at
            final.append(rec)
        else:
            logger.info("drop %s reason=%s", row["id"], reason)
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)
    write_jsonl(run_dir / "final.jsonl", final)
    write_json(run_dir / "run_summary.json", {
        "seeds": len(seeds),
        "paths": len(paths),
        "groups": len(groups),
        "synth_raw": len(raw_rows),
        "refined": len(refined),
        "final": len(final),
        "model": config.model,
        "walk_length": config.walk_length,
        "mix_lambda": config.mix_lambda,
    })
    logger.info("final=%d run_dir=%s", len(final), run_dir)
    return 0 if final else 1


if __name__ == "__main__":
    raise SystemExit(main())
