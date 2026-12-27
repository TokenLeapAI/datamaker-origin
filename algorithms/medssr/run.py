#!/usr/bin/env python3
"""MedSSR: knowledge-enhanced medical question synthesis and majority-vote labels."""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.parse import extract_choice, is_reasoning, parse_synth
from lib.retrieve import top_k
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


def format_question(item: dict) -> str:
    stem = item.get("question", "")
    options = item.get("options") or []
    if options and not any(opt[:2] in stem for opt in options):
        return stem.strip() + "\n" + "\n".join(options)
    return stem.strip()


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
    prompts = {name: load_text_prompt(config.project_root, name) for name in ("filter", "synth_plain", "synth_knowledge", "answer")}

    logger.info("=== Stage 1: Load seeds, corpus, rare-disease list ===")
    seeds = load_jsonl(config.seeds)
    corpus = load_jsonl(config.corpus)
    rare = json.loads(config.rare_diseases.read_text(encoding="utf-8"))
    write_jsonl(run_dir / "loaded_seeds.jsonl", seeds)
    write_jsonl(run_dir / "corpus.jsonl", corpus)
    write_json(run_dir / "rare_diseases.json", rare)
    logger.info("seeds=%d corpus=%d rare=%d", len(seeds), len(corpus), len(rare))

    logger.info("=== Stage 2: Reasoning seed filter ===")
    filter_rows = []
    reasoning_seeds = []
    for item in seeds:
        raw = chat(
            client,
            prompt=fill(prompts["filter"], question=item["question"]),
            name=f"filter:{item['id']}",
            model=config.model,
            temperature=0.0,
            max_tokens=32,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        keep = is_reasoning(raw)
        filter_rows.append({"id": item["id"], "response": raw, "keep": keep})
        logger.info("seed %s keep=%s resp=%s", item["id"], keep, (raw or "").strip()[:40])
        if keep:
            reasoning_seeds.append(item)
    write_jsonl(run_dir / "seed_filter.jsonl", filter_rows)
    write_jsonl(run_dir / "reasoning_seeds.jsonl", reasoning_seeds)
    logger.info("reasoning seeds=%d", len(reasoning_seeds))
    if len(reasoning_seeds) < 2:
        logger.info("not enough reasoning seeds")
        return 1

    logger.info("=== Stage 3: Distribution-controlled synthesis ===")
    retrieval_rows = []
    synth_rows = []
    for i in range(config.n_synth):
        pair = rng.sample(reasoning_seeds, 2)
        rho = rng.random()
        rare_flag = rho < config.alpha
        disease = None
        retrieved = []
        knowledge = ""
        if rare_flag:
            disease = rng.choice(rare)
            retrieved = top_k(disease, corpus, config.retrieve_k)
            knowledge = "\n\n".join(f"{d['title']}: {d['text']}" for d in retrieved)
            prompt = fill(
                prompts["synth_knowledge"],
                seed_question1=pair[0]["question"],
                seed_question2=pair[1]["question"],
                rare_disease=disease,
                medical_knowledge=knowledge,
            )
        else:
            prompt = fill(
                prompts["synth_plain"],
                seed_question1=pair[0]["question"],
                seed_question2=pair[1]["question"],
            )
        retrieval_rows.append(
            {
                "synth_id": f"syn-{i+1}",
                "rho": rho,
                "rare": rare_flag,
                "rare_disease": disease,
                "retrieved_ids": [d["id"] for d in retrieved],
                "seed_ids": [pair[0]["id"], pair[1]["id"]],
            }
        )
        parsed = None
        raw = ""
        for attempt in range(1, 3):
            raw = chat(
                client,
                prompt=prompt,
                name=f"synth:{i+1}:{attempt}",
                model=config.model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            parsed = parse_synth(raw)
            if parsed:
                break
            logger.info("synth parse fail %d attempt=%d", i + 1, attempt)
        if not parsed:
            logger.info("drop synth %d: unparsable", i + 1)
            continue
        rec = {
            "id": f"syn-{i+1}",
            "question": parsed["question"],
            "options": parsed["options"],
            "rare_disease": disease,
            "retrieved_ids": [d["id"] for d in retrieved],
            "seed_ids": [pair[0]["id"], pair[1]["id"]],
            "rho": rho,
            "raw": raw,
        }
        synth_rows.append(rec)
        logger.info("synth %s rare=%s disease=%s preview=%s", rec["id"], rare_flag, disease, rec["question"][:80].replace("\n", " "))
    write_jsonl(run_dir / "retrieval.jsonl", retrieval_rows)
    write_jsonl(run_dir / "synthetic_raw.jsonl", synth_rows)
    logger.info("synthetic=%d", len(synth_rows))

    logger.info("=== Stage 4: Offline majority-vote pseudo-labels ===")
    rollout_rows = []
    vote_rows = []
    labeled = []
    for item in synth_rows:
        qtext = format_question(item)
        answers = []
        for g in range(config.rollouts):
            raw = chat(
                client,
                prompt=fill(prompts["answer"], question=qtext),
                name=f"rollout:{item['id']}:{g+1}",
                model=config.model,
                temperature=config.rollout_temperature,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            choice = extract_choice(raw)
            rollout_rows.append({"id": item["id"], "rollout": g + 1, "choice": choice, "response": raw})
            if choice:
                answers.append(choice)
            logger.info("rollout %s #%d choice=%s", item["id"], g + 1, choice)
        counts = Counter(answers)
        majority = counts.most_common(1)[0][0] if counts else None
        vote_rows.append({"id": item["id"], "answers": answers, "counts": dict(counts), "y_majority": majority})
        if majority:
            labeled.append({**item, "votes": dict(counts), "y_majority": majority})
            logger.info("vote %s majority=%s counts=%s", item["id"], majority, dict(counts))
        else:
            logger.info("drop %s: no parseable votes", item["id"])
    write_jsonl(run_dir / "rollouts.jsonl", rollout_rows)
    write_jsonl(run_dir / "votes.jsonl", vote_rows)

    logger.info("=== Stage 5: Dedup ===")
    seen = set()
    decisions = []
    final_rows = []
    for item in labeled:
        key = " ".join(item["question"].lower().split())
        if key in seen:
            decisions.append({"id": item["id"], "keep": False, "reason": "duplicate"})
            logger.info("drop duplicate %s", item["id"])
            continue
        seen.add(key)
        decisions.append({"id": item["id"], "keep": True, "reason": "unique"})
        final_rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "options": item["options"],
                "y_majority": item["y_majority"],
                "votes": item["votes"],
                "rare_disease": item["rare_disease"],
                "retrieved_ids": item["retrieved_ids"],
                "seed_ids": item["seed_ids"],
                "model": config.model,
                "generated_at": now,
            }
        )
    write_jsonl(run_dir / "dedup_decisions.jsonl", decisions)
    write_jsonl(run_dir / "final.jsonl", final_rows)
    write_json(
        run_dir / "run_summary.json",
        {
            "seeds": len(seeds),
            "reasoning_seeds": len(reasoning_seeds),
            "synthetic": len(synth_rows),
            "labeled": len(labeled),
            "final": len(final_rows),
            "model": config.model,
            "alpha": config.alpha,
            "rollouts": config.rollouts,
            "artifacts": [
                "loaded_seeds.jsonl",
                "corpus.jsonl",
                "rare_diseases.json",
                "seed_filter.jsonl",
                "reasoning_seeds.jsonl",
                "retrieval.jsonl",
                "synthetic_raw.jsonl",
                "rollouts.jsonl",
                "votes.jsonl",
                "dedup_decisions.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final_rows), run_dir)
    return 0 if final_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
