#!/usr/bin/env python3
"""TRouter cold-start data synthesis: taxonomy expansion, QA generation, dedup, judge."""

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
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.parse import SemanticDeduper, format_nodes, parse_nodes, parse_qa, parse_score
from common_lib.llm import make_client

logger = logging.getLogger(__name__)

SUB_RULES = "Avoid overlap. Subcategories should be common query types under the domain, specific enough to guide routing."
DIFF_RULES = "Order easiest to hardest. Levels must be mutually exclusive and cover the subcategory."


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
    extra_body = {"reasoning": {"effort": str(reasoning)}} if reasoning else None
    for attempt in range(1, 4):
        if print_llm_io:
            logger.info("=== %s PROMPT BEGIN ===\n%s\n=== %s PROMPT END ===", name.upper(), prompt, name.upper())
        try:
            kwargs = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if extra_body:
                kwargs["extra_body"] = extra_body
            resp = client.chat.completions.create(**kwargs)
            raw = (resp.choices[0].message.content or "") if resp.choices else ""
        except Exception as exc:  # noqa: BLE001
            last = exc
            logger.warning("%s fail %d: %s", name, attempt, exc)
            continue
        if not isinstance(raw, str):
            raw = str(raw)
        if print_llm_io:
            logger.info("=== %s RESPONSE BEGIN ===\n%s\n=== %s RESPONSE END ===", name.upper(), raw, name.upper())
        return raw.strip()
    raise RuntimeError(f"{name}: {last}")


def critique(client, config, args, nodes, node_type, rules, tag) -> list[dict]:
    current = nodes
    for round_i in range(1, config.revise_rounds + 1):
        revise_prompt = fill(
            load_text_prompt(config.project_root, "revise"),
            NODE_TYPE=node_type,
            RULES=rules,
            NODE_SET=format_nodes(current, node_type),
        )
        revised_raw = chat(
            client,
            prompt=revise_prompt,
            name=f"revise_{tag}_r{round_i}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        revised = parse_nodes(revised_raw, node_type)
        if not revised:
            logger.info("revise parse failed for %s round %d; keeping current", tag, round_i)
            return current
        if [n["name"] for n in revised] == [n["name"] for n in current]:
            logger.info("revise unchanged for %s round %d", tag, round_i)
            return revised
        choice_prompt = fill(
            load_text_prompt(config.project_root, "choice"),
            NODE_TYPE=node_type,
            RULES=rules,
            SET_A=format_nodes(current, node_type),
            SET_B=format_nodes(revised, node_type),
        )
        choice_raw = chat(
            client,
            prompt=choice_prompt,
            name=f"choice_{tag}_r{round_i}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        prefer_b = "set b" in choice_raw.lower()
        current = revised if prefer_b else current
        logger.info("choice %s round %d -> %s", tag, round_i, "B" if prefer_b else "A")
    return current


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    args = parser.parse_args()
    config = load_config(Path(args.config))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    config = bind_run_output_dir(config, run_dir)
    setup_logging(config)
    client = make_client()

    logger.info("=== Stage 1: Load ===")
    domains = load_jsonl(config.domains)[: config.max_domains]
    write_jsonl(run_dir / "loaded_domains.jsonl", domains)
    logger.info("domains=%d", len(domains))

    logger.info("=== Stage 2: Subcategory taxonomy ===")
    sub_raw = []
    taxonomy = []
    for domain in domains:
        prompt = fill(
            load_text_prompt(config.project_root, "subcategory"),
            DOMAIN_NAME=domain["name"],
            DOMAIN_DEFINITION=domain["definition"],
            DOMAIN_EXAMPLE=domain["example"],
            MAX_N=config.max_subcategories,
        )
        raw = chat(
            client,
            prompt=prompt,
            name=f"sub_{domain['name']}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        nodes = parse_nodes(raw, "Subcategory")[: config.max_subcategories]
        sub_raw.append({"domain": domain["name"], "raw": raw, "nodes": nodes})
        logger.info("subcategories %s n=%d", domain["name"], len(nodes))
        if nodes:
            nodes = critique(client, config, args, nodes, "Subcategory", SUB_RULES, domain["name"])[: config.max_subcategories]
        taxonomy.append({**domain, "subcategories": nodes})
    write_jsonl(run_dir / "subcategories_raw.jsonl", sub_raw)

    logger.info("=== Stage 3: Difficulty taxonomy ===")
    diff_raw = []
    profiles = []
    for domain in taxonomy:
        for sub in domain["subcategories"]:
            prompt = fill(
                load_text_prompt(config.project_root, "difficulty"),
                DOMAIN_NAME=domain["name"],
                SUB_NAME=sub["name"],
                SUB_DEFINITION=sub["definition"],
                SUB_EXAMPLE=sub["example"],
                MAX_N=config.max_difficulty,
            )
            raw = chat(
                client,
                prompt=prompt,
                name=f"diff_{sub['name']}",
                model=config.model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            nodes = parse_nodes(raw, "Level")[: config.max_difficulty]
            diff_raw.append({"domain": domain["name"], "subcategory": sub["name"], "raw": raw, "nodes": nodes})
            logger.info("difficulty %s/%s n=%d", domain["name"], sub["name"], len(nodes))
            if nodes:
                nodes = critique(client, config, args, nodes, "Level", DIFF_RULES, f"{domain['name']}_{sub['name']}")[: config.max_difficulty]
            sub["difficulties"] = nodes
            for diff in nodes:
                profiles.append({"domain": domain, "subcategory": sub, "difficulty": diff})
    write_jsonl(run_dir / "difficulty_raw.jsonl", diff_raw)
    write_json(run_dir / "taxonomy.json", taxonomy)

    logger.info("=== Stage 4: QA generation ===")
    qa_raw = []
    qa_tmpl = load_text_prompt(config.project_root, "qa")
    for profile in profiles:
        prompt = fill(
            qa_tmpl,
            DOMAIN_NAME=profile["domain"]["name"],
            DOMAIN_DEFINITION=profile["domain"]["definition"],
            SUB_NAME=profile["subcategory"]["name"],
            SUB_DEFINITION=profile["subcategory"]["definition"],
            DIFF_NAME=profile["difficulty"]["name"],
            DIFF_DEFINITION=profile["difficulty"]["definition"],
            N=config.qa_per_profile,
        )
        raw = chat(
            client,
            prompt=prompt,
            name=f"qa_{profile['subcategory']['name']}_{profile['difficulty']['name']}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        pairs = parse_qa(raw)
        logger.info("qa %s/%s parsed=%d", profile["subcategory"]["name"], profile["difficulty"]["name"], len(pairs))
        for i, pair in enumerate(pairs, start=1):
            qa_raw.append({
                "id": f"{profile['domain']['name']}|{profile['subcategory']['name']}|{profile['difficulty']['name']}|{i}",
                "domain": profile["domain"]["name"],
                "subcategory": profile["subcategory"]["name"],
                "difficulty": profile["difficulty"]["name"],
                "question": pair["question"],
                "answer": pair["answer"],
            })
    write_jsonl(run_dir / "qa_raw.jsonl", qa_raw)

    logger.info("=== Stage 5: Near-duplicate filter ===")
    deduper = SemanticDeduper(config.sim_threshold)
    logger.info("dedup backend=%s threshold=%.2f", deduper.backend, config.sim_threshold)
    kept = []
    decisions = []
    for row in qa_raw:
        dup = False
        for prev in kept:
            sim = deduper.similarity(row["question"], prev["question"])
            if sim > config.sim_threshold:
                dup = True
                decisions.append({"id": row["id"], "keep": False, "sim": sim, "against": prev["id"], "backend": deduper.backend})
                logger.info("drop dup %s sim=%.3f", row["id"], sim)
                break
        if not dup:
            kept.append(row)
            decisions.append({"id": row["id"], "keep": True, "backend": deduper.backend})
    write_jsonl(run_dir / "dedup_decisions.jsonl", decisions)
    write_jsonl(run_dir / "qa_dedup.jsonl", kept)
    logger.info("qa kept=%d dropped=%d", len(kept), len(qa_raw) - len(kept))

    logger.info("=== Stage 6: Judge + cost stand-in ===")
    judge_tmpl = load_text_prompt(config.project_root, "judge")
    final = []
    generated_at = datetime.now(timezone.utc).isoformat()
    for row in kept:
        raw = chat(
            client,
            prompt=fill(judge_tmpl, QUESTION=row["question"], ANSWER=row["answer"]),
            name=f"judge_{row['id']}",
            model=config.model,
            temperature=0.0,
            max_tokens=32,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        try:
            performance = parse_score(raw)
        except ValueError:
            performance = 0.0
            logger.info("judge parse fail %s raw=%s", row["id"], raw[:80])
        cost = max(1, len((row["question"] + " " + row["answer"]).split())) / 100.0
        rec = {**row, "performance": performance, "cost": cost, "model": config.model, "generated_at": generated_at}
        final.append(rec)
        logger.info("judge %s perf=%.2f cost=%.3f", row["id"], performance, cost)
    write_jsonl(run_dir / "final.jsonl", final)
    write_json(run_dir / "run_summary.json", {
        "domains": len(domains),
        "profiles": len(profiles),
        "qa_raw": len(qa_raw),
        "qa_kept": len(kept),
        "final": len(final),
        "model": config.model,
    })
    logger.info("final=%d run_dir=%s", len(final), run_dir)
    return 0 if final else 1


if __name__ == "__main__":
    raise SystemExit(main())
