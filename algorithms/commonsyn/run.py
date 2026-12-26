#!/usr/bin/env python3
"""CommonSyn: 2-seed expansion, multi-strategy generation, QD selection."""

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
from lib.parse import (
    covers_keywords,
    parse_added_keywords,
    parse_cot_sentence,
    parse_scores,
    split_sentences,
    word_count,
)
from lib.select import global_diversity, local_diversity, min_max_norm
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


def fewshot_block(rows: list[dict], k: int, rng: random.Random) -> str:
    picks = rows if len(rows) <= k else rng.sample(rows, k)
    lines = []
    for row in picks:
        concepts = ", ".join(row.get("concepts") or [])
        lines.append(f"Keywords: {concepts}\nSentence: {row.get('sentence', '')}")
    return "\n\n".join(lines)


def concept_prompt(concepts: list[str]) -> str:
    return ", ".join(concepts)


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
    prompts = {
        name: load_text_prompt(config.project_root, name)
        for name in ("expand", "fewshot", "cot", "quality")
    }

    logger.info("=== Stage 1: Load seeds ===")
    seeds = load_jsonl(config.seeds)
    fewshot = load_jsonl(config.fewshot)
    write_jsonl(run_dir / "loaded_seeds.jsonl", seeds)
    write_jsonl(run_dir / "loaded_fewshot.jsonl", fewshot)
    logger.info("seeds=%d fewshot=%d", len(seeds), len(fewshot))

    logger.info("=== Stage 2: 2-seed expansion ===")
    expanded_raw = []
    concept_sets = []
    for seed in seeds:
        concepts = [c.lower() for c in seed["concepts"]]
        anchors = rng.sample(concepts, 2) if len(concepts) >= 2 else concepts
        prompt = fill(
            prompts["expand"],
            NUM_TO_ADD=config.num_to_add,
            SEED_KEYWORDS=", ".join(anchors),
        )
        raw = chat(
            client,
            prompt=prompt,
            name=f"expand_{seed['id']}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        added = parse_added_keywords(raw, anchors, config.num_to_add)
        expanded = anchors + added
        row = {
            "id": seed["id"] + "-exp",
            "seed_id": seed["id"],
            "anchors": anchors,
            "added": added,
            "concepts": expanded,
            "raw": raw,
        }
        expanded_raw.append(row)
        if added:
            concept_sets.append(row)
            logger.info("expanded %s -> %s", seed["id"], expanded)
        else:
            logger.warning("expansion failed %s; keeping anchors", seed["id"])
            concept_sets.append({**row, "concepts": anchors})
    write_jsonl(run_dir / "expanded_raw.jsonl", expanded_raw)
    write_jsonl(run_dir / "concept_sets.jsonl", concept_sets)
    logger.info("concept_sets=%d", len(concept_sets))

    logger.info("=== Stage 3: Three-strategy candidate generation ===")
    dyn_rows, ms_rows, cot_rows, all_cands = [], [], [], []
    for cs in concept_sets:
        problem = concept_prompt(cs["concepts"])
        # Dynamic few-shot: one sentence at a time with resampled exemplars.
        dyn_sents = []
        for i in range(config.n_candidates):
            prompt = fill(
                prompts["fewshot"],
                NUM_KEYWORDS=len(cs["concepts"]),
                N=1,
                PROBLEM=problem,
                FEWSHOT=fewshot_block(fewshot, config.fewshot_k, rng),
            )
            raw = chat(
                client,
                prompt=prompt,
                name=f"dyn_{cs['id']}_{i}",
                model=config.model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            sents = split_sentences(raw, 1)
            sent = sents[0] if sents else raw.strip().splitlines()[-1]
            dyn_sents.append(sent)
            item = {
                "id": f"{cs['id']}-dyn-{i}",
                "concept_id": cs["id"],
                "concepts": cs["concepts"],
                "strategy": "dyn",
                "sentence": sent,
            }
            dyn_rows.append(item)
            all_cands.append(item)
        # Multi-sentence few-shot: N sentences in one call.
        prompt = fill(
            prompts["fewshot"],
            NUM_KEYWORDS=len(cs["concepts"]),
            N=config.n_candidates,
            PROBLEM=problem,
            FEWSHOT=fewshot_block(fewshot, config.fewshot_k, rng),
        )
        raw = chat(
            client,
            prompt=prompt,
            name=f"ms_{cs['id']}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        for i, sent in enumerate(split_sentences(raw, config.n_candidates)):
            item = {
                "id": f"{cs['id']}-ms-{i}",
                "concept_id": cs["id"],
                "concepts": cs["concepts"],
                "strategy": "ms",
                "sentence": sent,
            }
            ms_rows.append(item)
            all_cands.append(item)
        # CoT: one sentence per call.
        for i in range(config.n_candidates):
            prompt = fill(
                prompts["cot"],
                NUM_KEYWORDS=len(cs["concepts"]),
                PROBLEM=problem,
            )
            raw = chat(
                client,
                prompt=prompt,
                name=f"cot_{cs['id']}_{i}",
                model=config.model,
                temperature=config.temperature,
                max_tokens=max(config.max_tokens, 768),
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            sent = parse_cot_sentence(raw)
            item = {
                "id": f"{cs['id']}-cot-{i}",
                "concept_id": cs["id"],
                "concepts": cs["concepts"],
                "strategy": "cot",
                "sentence": sent,
                "raw": raw,
            }
            cot_rows.append(item)
            all_cands.append(item)
        logger.info("generated candidates for %s dyn=%d", cs["id"], len(dyn_sents))
    write_jsonl(run_dir / "candidates_dyn.jsonl", dyn_rows)
    write_jsonl(run_dir / "candidates_ms.jsonl", ms_rows)
    write_jsonl(run_dir / "candidates_cot.jsonl", cot_rows)
    write_jsonl(run_dir / "candidates_all.jsonl", all_cands)
    logger.info("candidates=%d", len(all_cands))

    logger.info("=== Stage 4: Coverage + length filter ===")
    kept, dropped = [], []
    for item in all_cands:
        sent = item.get("sentence") or ""
        ok = bool(sent) and covers_keywords(sent, item["concepts"]) and word_count(sent) <= config.max_words
        if ok:
            kept.append(item)
        else:
            dropped.append({**item, "reason": "coverage_or_length"})
            logger.info("drop %s coverage/length: %s", item["id"], sent[:80])
    write_jsonl(run_dir / "coverage_kept.jsonl", kept)
    write_jsonl(run_dir / "coverage_dropped.jsonl", dropped)
    logger.info("coverage_kept=%d dropped=%d", len(kept), len(dropped))

    logger.info("=== Stage 5: Quality scoring ===")
    by_concept: dict[str, list[dict]] = {}
    for item in kept:
        by_concept.setdefault(item["concept_id"], []).append(item)
    quality_rows = []
    quality_kept = []
    for cs in concept_sets:
        group = by_concept.get(cs["id"], [])
        if not group:
            continue
        sentence_list = "\n".join(f"{i+1}. {row['sentence']}" for i, row in enumerate(group))
        prompt = fill(
            prompts["quality"],
            NUM_SENTENCES=len(group),
            CONCEPT_SET=concept_prompt(cs["concepts"]),
            SENTENCE_LIST=sentence_list,
        )
        raw = chat(
            client,
            prompt=prompt,
            name=f"quality_{cs['id']}",
            model=config.model,
            temperature=0.0,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        scores = parse_scores(raw, len(group))
        for row, score in zip(group, scores):
            scored = dict(row)
            scored["quality"] = score
            quality_rows.append(scored)
            if score >= config.quality_threshold:
                quality_kept.append(scored)
            else:
                logger.info("quality drop %s Q=%d", row["id"], score)
    write_jsonl(run_dir / "quality_scores.jsonl", quality_rows)
    write_jsonl(run_dir / "quality_kept.jsonl", quality_kept)
    logger.info("quality_kept=%d / %d", len(quality_kept), len(quality_rows))

    logger.info("=== Stage 6: Local diversity selection ===")
    local_groups: dict[str, list[dict]] = {}
    for item in quality_kept:
        local_groups.setdefault(item["concept_id"], []).append(item)
    local_selected = []
    for cid, group in local_groups.items():
        scores = local_diversity([g["sentence"] for g in group])
        ranked = sorted(zip(group, scores), key=lambda pair: pair[1], reverse=True)
        for row, dloc in ranked[: config.local_k]:
            item = dict(row)
            item["d_local"] = dloc
            local_selected.append(item)
            logger.info("local keep %s d_local=%.3f", row["id"], dloc)
    write_jsonl(run_dir / "local_selected.jsonl", local_selected)
    logger.info("local_selected=%d", len(local_selected))

    logger.info("=== Stage 7: Global selection ===")
    if not local_selected:
        write_jsonl(run_dir / "final.jsonl", [])
        write_json(run_dir / "run_summary.json", {"counts": {"final": 0}})
        return 1
    dglob = global_diversity([row["sentence"] for row in local_selected])
    qn = min_max_norm([float(row["quality"]) for row in local_selected])
    dn = min_max_norm(dglob)
    scored = []
    for row, q, d, dg in zip(local_selected, qn, dn, dglob):
        item = {
            "prompt": concept_prompt(row["concepts"]),
            "completion": row["sentence"],
            "quality": row["quality"],
            "diversity": dg,
            "score": q + d,
            "strategy": row["strategy"],
            "concept_set": row["concepts"],
            "id": row["id"],
        }
        scored.append(item)
    scored.sort(key=lambda r: r["score"], reverse=True)
    write_jsonl(run_dir / "global_scores.jsonl", scored)
    final = scored[: config.final_k]
    write_jsonl(run_dir / "final.jsonl", final)
    logger.info("final=%d", len(final))

    summary = {
        "counts": {
            "seeds": len(seeds),
            "concept_sets": len(concept_sets),
            "candidates": len(all_cands),
            "coverage_kept": len(kept),
            "quality_kept": len(quality_kept),
            "local_selected": len(local_selected),
            "final": len(final),
        },
        "hyperparameters": {
            "model": config.model,
            "n_candidates": config.n_candidates,
            "quality_threshold": config.quality_threshold,
            "local_k": config.local_k,
            "final_k": config.final_k,
        },
        "artifacts": [
            "loaded_seeds.jsonl",
            "concept_sets.jsonl",
            "candidates_all.jsonl",
            "coverage_kept.jsonl",
            "quality_kept.jsonl",
            "local_selected.jsonl",
            "global_scores.jsonl",
            "final.jsonl",
        ],
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("wrote %s", run_dir)
    return 0 if final else 1


if __name__ == "__main__":
    raise SystemExit(main())
