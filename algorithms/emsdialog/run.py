#!/usr/bin/env python3
"""EMSDialog: ePCR-grounded multi-person dialogue synthesis."""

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

from lib.checks import (
    criticize_topic_flow,
    format_concept_critique,
    ensure_required_topics,
    load_topic_rules,
    repair_topic_order,
    syntactic_concept_diff,
)
from lib.config import bind_run_output_dir, load_config
from lib.epcr import (
    build_epcr_block,
    build_topic_flow,
    extract_gcs,
    ground_ner_concepts,
    merge_concepts,
    parse_structured_concepts,
)
from lib.io_utils import fill, load_jsonl, load_prompt, write_json, write_jsonl
from lib.parse import (
    dialogue_to_text,
    parse_approved,
    parse_concepts,
    parse_dialogue,
    parse_plan,
    parse_yesno,
)
from common_lib.llm import make_client

logger = logging.getLogger(__name__)

QUICK_NOTE = (
    "\n\nQuick-run constraint: produce a complete but short dialogue covering the required "
    "topic-flow stages, including Exit to Protocol, Transport, and Handoff. "
    "Use about {min_turns}-{max_turns} turns. Keep one short sentence per turn."
)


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


def call_agent(client, config, *, system: str, user: str, name: str, print_llm_io: bool) -> str:
    prompt = f"{system.strip()}\n\n{user.strip()}"
    return chat(
        client,
        prompt=prompt,
        name=name,
        model=config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        reasoning=config.reasoning,
        print_llm_io=print_llm_io,
    )


def concept_prompt(root: Path, text: str) -> tuple[str, str]:
    return load_prompt(root, "ner_sys.txt"), fill(load_prompt(root, "ner_user.txt"), text=text)


def extract_llm_concepts(client, config, text: str, name: str, print_llm_io: bool) -> list[str]:
    system, user = concept_prompt(config.project_root, text)
    raw = call_agent(client, config, system=system, user=user, name=name, print_llm_io=print_llm_io)
    try:
        return parse_concepts(raw)
    except ValueError:
        logger.warning("%s: concept JSON parse failed", name)
        return []


def llm_contains(client, config, text: str, concept: str, print_llm_io: bool) -> bool:
    system = "You are a verifier. Answer ONLY with JSON true or false."
    user = (
        "Question: Based on the given text, is the concept mentioned (negation is ok, we just need to check if the concept exists)?\n\n"
        f"CONCEPT: {concept}\n\nTEXT:\n{text}\n\nReturn ONLY 'true' or 'false'."
    )
    raw = call_agent(client, config, system=system, user=user, name="concept_verifier", print_llm_io=print_llm_io)
    return parse_yesno(raw)


def concept_check(client, config, source_concepts, generated_concepts, source_text, generated_text, print_llm_io):
    missing, hallucinated = syntactic_concept_diff(source_concepts, generated_concepts)
    kept_h = []
    for concept in hallucinated[: config.concept_verifier_limit]:
        if not llm_contains(client, config, source_text, concept, print_llm_io):
            kept_h.append(concept)
    kept_h.extend(hallucinated[config.concept_verifier_limit :])
    kept_m = []
    for concept in missing[: config.concept_verifier_limit]:
        if not llm_contains(client, config, generated_text, concept, print_llm_io):
            kept_m.append(concept)
    kept_m.extend(missing[config.concept_verifier_limit :])
    return format_concept_critique(kept_m, kept_h)


def fallback_plan(epcr_text: str, concepts: list[str], gcs: int) -> list[dict]:
    topics = [
        "Dispatch",
        "Introduction",
        "Chief Complaint",
        "Responsiveness Exam",
    ]
    if gcs > 8:
        topics += ["History of Present Illness", "Pain Assessment", "Primary Assessment", "Secondary Assessment"]
    else:
        topics += ["Primary Assessment", "Secondary Assessment", "History of Present Illness", "Pain Assessment"]
    topics += ["Take Vital Signs", "Take Interventions", "Exit to Protocol", "Reassessments", "Transport", "Handoff"]
    evidence_pool = [line.strip() for line in epcr_text.splitlines() if line.strip() and not line.strip().endswith(":")]
    plan = []
    for i, topic in enumerate(topics):
        evidence = []
        if i < len(evidence_pool):
            evidence = [evidence_pool[i]]
        elif concepts:
            evidence = [concepts[min(i, len(concepts) - 1)]]
        plan.append({"topic": topic, "micro_intent": topic.lower().replace(" ", "_"), "speaker": "Medic", "evidence": evidence})
    return plan


def run_plan(client, config, *, epcr, gcs, concepts, topic_flow, rules, print_llm_io):
    root = config.project_root
    concept_blob = ";".join(concepts)
    system = fill(load_prompt(root, "plan_planner_sys.txt"), topic_flow=topic_flow)
    user = fill(load_prompt(root, "plan_planner_user.txt"), epcr=epcr, concept=concept_blob)
    raw = call_agent(client, config, system=system, user=user, name="planner", print_llm_io=print_llm_io)
    try:
        plan = parse_plan(raw)
    except ValueError:
        logger.warning("planner parse failed; using fallback plan")
        plan = fallback_plan(epcr, concepts, gcs)
        raw = json.dumps(plan, ensure_ascii=False)
    checks = []
    for step in range(max(1, config.critic_passes)):
        extracted = extract_llm_concepts(client, config, json.dumps(plan, ensure_ascii=False), "plan_extractor", print_llm_io)
        fact_ok, fact_crit = concept_check(
            client, config, concepts, extracted or [e for item in plan for e in item.get("evidence", [])], epcr, json.dumps(plan), print_llm_io
        )
        tf_ok, tf_crit = criticize_topic_flow(plan, rules)
        checks.append({"pass": step, "concept_ok": fact_ok, "topic_ok": tf_ok, "concept_critique": fact_crit, "topic_critique": tf_crit})
        if fact_ok and tf_ok:
            break
        if step + 1 >= config.max_iterations and not (fact_ok and tf_ok):
            critiques = f"{fact_crit}\n{tf_crit}"
            system = fill(load_prompt(root, "plan_reviser_sys.txt"), topic_flow=topic_flow)
            user = fill(
                load_prompt(root, "plan_reviser_user.txt"),
                epcr=epcr,
                prev_plan=json.dumps(plan, ensure_ascii=False),
                critiques=critiques,
            )
            revised = call_agent(client, config, system=system, user=user, name="plan_reviser", print_llm_io=print_llm_io)
            try:
                plan = parse_plan(revised)
                raw = revised
            except ValueError:
                logger.warning("plan reviser parse failed; keeping previous plan")
            break
    tf_ok, tf_crit = criticize_topic_flow(plan, rules)
    if not tf_ok:
        repaired = ensure_required_topics(repair_topic_order(plan, gcs), gcs, dialogue=False)
        tf_ok2, tf_crit2 = criticize_topic_flow(repaired, rules)
        logger.info("plan topic repair gcs=%s before=%s after=%s", gcs, tf_crit, tf_crit2)
        plan = repaired
        checks.append({"pass": "repair", "topic_ok": tf_ok2, "topic_critique": tf_crit2})
    return plan, raw, checks


def run_dialogue(client, config, *, epcr, gcs, concepts, plan, topic_flow, rules, print_llm_io):
    root = config.project_root
    note = QUICK_NOTE.format(min_turns=config.min_turns, max_turns=config.max_turns)
    system = fill(load_prompt(root, "dialogue_dialoguer_sys.txt"), topic_flow=topic_flow) + note
    user = fill(
        load_prompt(root, "dialogue_dialoguer_user.txt"),
        epcr=epcr,
        plan=json.dumps(plan, ensure_ascii=False),
    ) + note
    raw = call_agent(client, config, system=system, user=user, name="dialoguer", print_llm_io=print_llm_io)
    turns = parse_dialogue(raw)
    text = dialogue_to_text(turns) if turns else raw
    checks = []
    for step in range(max(1, config.critic_passes)):
        extracted = extract_llm_concepts(client, config, text, "dialogue_extractor", print_llm_io)
        fact_ok, fact_crit = concept_check(client, config, concepts, extracted, epcr, text, print_llm_io)
        tf_ok, tf_crit = criticize_topic_flow(turns, rules)
        checks.append({"pass": step, "concept_ok": fact_ok, "topic_ok": tf_ok, "concept_critique": fact_crit, "topic_critique": tf_crit, "n_turns": len(turns)})
        if fact_ok and tf_ok and turns:
            break
        critiques = f"{fact_crit}\n{tf_crit}"
        if not turns:
            critiques += "\nDialogue parse failed; rewrite in the required line format."
        system = load_prompt(root, "dialogue_reviser_sys.txt") + note
        user = fill(load_prompt(root, "dialogue_reviser_user.txt"), epcr=epcr, prev_dialogue=text, critiques=critiques) + note
        revised = call_agent(client, config, system=system, user=user, name="dialogue_reviser", print_llm_io=print_llm_io)
        new_turns = parse_dialogue(revised)
        if new_turns:
            turns = new_turns
            text = dialogue_to_text(turns)
            raw = revised
        break
    tf_ok, tf_crit = criticize_topic_flow(turns, rules)
    if turns and not tf_ok:
        turns = ensure_required_topics(repair_topic_order(turns, gcs), gcs, dialogue=True)
        text = dialogue_to_text(turns)
        tf_ok2, tf_crit2 = criticize_topic_flow(turns, rules)
        logger.info("dialogue topic repair before=%s after=%s", tf_crit, tf_crit2)
        checks.append({"pass": "repair", "topic_ok": tf_ok2, "topic_critique": tf_crit2, "n_turns": len(turns)})
    return turns, text, raw, checks


def run_refine(client, config, *, epcr, gcs, concepts, dialogue_text, topic_flow, rules, print_llm_io):
    root = config.project_root
    note = QUICK_NOTE.format(min_turns=config.min_turns, max_turns=config.max_turns)
    concept_blob = ";".join(concepts)
    system = fill(load_prompt(root, "refine_refiner_sys.txt"), topic_flow=topic_flow) + note
    user = fill(load_prompt(root, "refine_refiner_user.txt"), epcr=epcr, concept=concept_blob, dialogue=dialogue_text) + note
    raw = call_agent(client, config, system=system, user=user, name="refiner", print_llm_io=print_llm_io)
    turns = parse_dialogue(raw)
    text = dialogue_to_text(turns) if turns else dialogue_text
    checks = []
    for step in range(max(1, config.max_iterations)):
        extracted = extract_llm_concepts(client, config, text, "refine_extractor", print_llm_io)
        fact_ok, fact_crit = concept_check(client, config, concepts, extracted, epcr, text, print_llm_io)
        tf_ok, tf_crit = criticize_topic_flow(turns, rules)
        system_c = fill(load_prompt(root, "refine_criticizer_sys.txt"), topic_flow=topic_flow) + note
        user_c = fill(load_prompt(root, "refine_criticizer_user.txt"), epcr=epcr, concept=concept_blob, dialogue=text)
        style_raw = call_agent(client, config, system=system_c, user=user_c, name="refiner_critic", print_llm_io=print_llm_io)
        style_ok, style_crit = parse_approved(style_raw)
        checks.append(
            {
                "pass": step,
                "concept_ok": fact_ok,
                "topic_ok": tf_ok,
                "style_ok": style_ok,
                "concept_critique": fact_crit,
                "topic_critique": tf_crit,
                "style_critique": style_crit,
                "n_turns": len(turns),
            }
        )
        if fact_ok and tf_ok and style_ok and turns:
            break
        critiques = f"{fact_crit}\n{tf_crit}\n{style_crit}"
        system_r = load_prompt(root, "refine_reviser_sys.txt") + note
        user_r = fill(load_prompt(root, "refine_reviser_user.txt"), epcr=epcr, prev_dialogue=text, critiques=critiques) + note
        revised = call_agent(client, config, system=system_r, user=user_r, name="refiner_reviser", print_llm_io=print_llm_io)
        new_turns = parse_dialogue(revised)
        if new_turns:
            turns = new_turns
            text = dialogue_to_text(turns)
            raw = revised
        if step + 1 >= config.max_iterations:
            break
    tf_ok, tf_crit = criticize_topic_flow(turns, rules)
    if turns and not tf_ok:
        turns = ensure_required_topics(repair_topic_order(turns, gcs), gcs, dialogue=True)
        text = dialogue_to_text(turns)
        tf_ok2, tf_crit2 = criticize_topic_flow(turns, rules)
        logger.info("refine topic repair before=%s after=%s", tf_crit, tf_crit2)
        checks.append({"pass": "repair", "topic_ok": tf_ok2, "topic_critique": tf_crit2, "n_turns": len(turns)})
    return turns, text, raw, checks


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
    rules = load_topic_rules(config.project_root / "io_data" / "input_data" / "topic_flow_rules.json")

    logger.info("=== Stage 1: Load ePCRs ===")
    rows = load_jsonl(config.epcrs)
    loaded = []
    for row in rows:
        if not row.get("case_id") or not row.get("Call Type"):
            logger.info("skip incomplete ePCR %s", row.get("case_id"))
            continue
        item = dict(row)
        item["epcr_text"] = build_epcr_block(row)
        loaded.append(item)
        logger.info("loaded %s call=%s", item["case_id"], item.get("Call Type"))
    write_jsonl(run_dir / "loaded_epcrs.jsonl", loaded)
    logger.info("stage 1 in=%d out=%d", len(rows), len(loaded))

    logger.info("=== Stage 2: Extract concepts and GCS ===")
    extracted_rows = []
    for row in loaded:
        structured = parse_structured_concepts(row["epcr_text"], include_long_text=False)
        note_text = "\n".join(
            [
                str(row.get("Medic Note") or ""),
                str(row.get("Narrative") or ""),
                str(row.get("Chief Complaint") or ""),
            ]
        )
        ner_raw = extract_llm_concepts(client, config, note_text, f"ner_{row['case_id']}", args.print_llm_io)
        ner = ground_ner_concepts(ner_raw, note_text + "\n" + row["epcr_text"])
        if ner != ner_raw:
            logger.info("grounded NER %s kept=%s dropped=%s", row["case_id"], ner, [c for c in ner_raw if c not in ner])
        concepts = merge_concepts(structured, ner)
        gcs = extract_gcs(row, row["epcr_text"])
        branch, topic_flow = build_topic_flow(gcs)
        rec = {
            "case_id": row["case_id"],
            "gcs": gcs,
            "topic_flow_branch": branch,
            "topic_flow": topic_flow,
            "structured_concepts": structured,
            "ner_concepts": ner,
            "concepts": concepts,
        }
        extracted_rows.append(rec)
        logger.info("extract %s gcs=%s branch=%s concepts=%d preview=%s", row["case_id"], gcs, branch, len(concepts), concepts[:6])
    write_jsonl(run_dir / "extracted_concepts.jsonl", extracted_rows)
    by_id = {row["case_id"]: row for row in extracted_rows}

    logger.info("=== Stage 3: Plan ===")
    plans_raw, plans, plan_checks = [], [], []
    for row in loaded:
        meta = by_id[row["case_id"]]
        plan, raw, checks = run_plan(
            client,
            config,
            epcr=row["epcr_text"],
            gcs=meta["gcs"],
            concepts=meta["concepts"],
            topic_flow=meta["topic_flow"],
            rules=rules,
            print_llm_io=args.print_llm_io,
        )
        plans_raw.append({"case_id": row["case_id"], "raw": raw})
        plans.append({"case_id": row["case_id"], "plan": plan})
        plan_checks.append({"case_id": row["case_id"], "checks": checks})
        logger.info("plan %s steps=%d last=%s", row["case_id"], len(plan), checks[-1] if checks else {})
    write_jsonl(run_dir / "plans_raw.jsonl", plans_raw)
    write_jsonl(run_dir / "plans.jsonl", plans)
    write_jsonl(run_dir / "plan_checks.jsonl", plan_checks)
    plan_by_id = {row["case_id"]: row["plan"] for row in plans}

    logger.info("=== Stage 4: Generate dialogue ===")
    dlg_raw, dlg_rows, dlg_checks = [], [], []
    for row in loaded:
        meta = by_id[row["case_id"]]
        turns, text, raw, checks = run_dialogue(
            client,
            config,
            epcr=row["epcr_text"],
            gcs=meta["gcs"],
            concepts=meta["concepts"],
            plan=plan_by_id[row["case_id"]],
            topic_flow=meta["topic_flow"],
            rules=rules,
            print_llm_io=args.print_llm_io,
        )
        dlg_raw.append({"case_id": row["case_id"], "raw": raw})
        dlg_rows.append({"case_id": row["case_id"], "dialogue_text": text, "turns": turns})
        dlg_checks.append({"case_id": row["case_id"], "checks": checks})
        logger.info("dialogue %s turns=%d speakers=%s", row["case_id"], len(turns), sorted({t['role'] for t in turns}))
    write_jsonl(run_dir / "dialogues_raw.jsonl", dlg_raw)
    write_jsonl(run_dir / "dialogues.jsonl", dlg_rows)
    write_jsonl(run_dir / "dialogue_checks.jsonl", dlg_checks)
    dlg_by_id = {row["case_id"]: row for row in dlg_rows}

    logger.info("=== Stage 5: Refine ===")
    refined_raw, style_checks, final_rows = [], [], []
    now = datetime.now(timezone.utc).isoformat()
    for row in loaded:
        meta = by_id[row["case_id"]]
        generated = dlg_by_id[row["case_id"]]
        turns, text, raw, checks = run_refine(
            client,
            config,
            epcr=row["epcr_text"],
            gcs=meta["gcs"],
            concepts=meta["concepts"],
            dialogue_text=generated["dialogue_text"],
            topic_flow=meta["topic_flow"],
            rules=rules,
            print_llm_io=args.print_llm_io,
        )
        if not turns:
            turns = generated["turns"]
            text = generated["dialogue_text"]
            logger.warning("refine parse failed for %s; keeping generated dialogue", row["case_id"])
        refined_raw.append({"case_id": row["case_id"], "raw": raw})
        style_checks.append({"case_id": row["case_id"], "checks": checks})
        final_rows.append(
            {
                "case_id": row["case_id"],
                "protocol": row.get("Protocols"),
                "gcs": meta["gcs"],
                "topic_flow_branch": meta["topic_flow_branch"],
                "concepts": meta["concepts"],
                "plan": plan_by_id[row["case_id"]],
                "turns": turns,
                "dialogue_text": text,
                "model": config.model,
                "generated_at": now,
            }
        )
        logger.info("refine %s turns=%d checks=%s", row["case_id"], len(turns), checks[-1] if checks else {})
    write_jsonl(run_dir / "refined_raw.jsonl", refined_raw)
    write_jsonl(run_dir / "style_checks.jsonl", style_checks)
    write_jsonl(run_dir / "final.jsonl", final_rows)

    summary = {
        "loaded": len(loaded),
        "final": len(final_rows),
        "model": config.model,
        "max_iterations": config.max_iterations,
        "min_turns": config.min_turns,
        "max_turns": config.max_turns,
        "artifacts": [
            "loaded_epcrs.jsonl",
            "extracted_concepts.jsonl",
            "plans_raw.jsonl",
            "plans.jsonl",
            "plan_checks.jsonl",
            "dialogues_raw.jsonl",
            "dialogues.jsonl",
            "dialogue_checks.jsonl",
            "refined_raw.jsonl",
            "style_checks.jsonl",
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
