#!/usr/bin/env python3
"""MEDCO: EHR evidence extraction + LLM text-attributed medical KG."""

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
from lib.parse import parse_description, parse_relation
from lib.relations import (
    ABSTAIN,
    PX_AS_CODEA,
    RX_AS_CODEA,
    RX_AS_CODEB_IN_PX_RX,
    SYMMETRIC_LABELS,
    allowed_labels,
    relation_block,
    type_key,
)
from lib.stats import extract_pair_stats, pair_passes
from common_lib.llm import make_client

logger = logging.getLogger(__name__)
_ATTEMPTS = 2

TYPE_DIS = {"dx": "CCS diagnosis code", "px": "CCS procedure code", "rx": "ATC drug code"}
TYPE_HINT = {"dx": "CCS diagnosis", "px": "CCS procedure", "rx": "ATC drug"}
GUIDANCE = {
    "dx": (
        "Define the condition succinctly; typical clinical presentation and key red flags; common etiologies; "
        "major risk factors and prevalent comorbidities; core diagnostic approach; brief management overview; "
        "complications to watch for. Keep to class-level statements."
    ),
    "px": (
        "State the procedure purpose and primary indications; prerequisites/contraindications; high-level how it "
        "fits in the care pathway; immediate and delayed risks; typical monitoring/aftercare; common alternatives."
    ),
    "rx": (
        "Identify the pharmacologic class and plain-language mechanism; core indications; major contraindications; "
        "high-signal interaction patterns; serious or frequent adverse effects and monitoring. No doses."
    ),
}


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
    for attempt in range(1, _ATTEMPTS + 1):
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
        return raw
    raise RuntimeError(f"{name}: {last}")


def fmt(value, nd=4) -> str:
    if value is None:
        return "NA"
    try:
        return f"{float(value):.{nd}f}"
    except (TypeError, ValueError):
        return "NA"


def eight_metrics(row: dict) -> dict:
    return {
        "P_co_12": row.get("P_co_12"),
        "PMI_12": row.get("PMI_12"),
        "P_co_21": row.get("P_co_21"),
        "PMI_21": row.get("PMI_21"),
        "P_temp_12": row.get("P_temp_12"),
        "tPMI_12": row.get("tPMI_12"),
        "P_temp_21": row.get("P_temp_21"),
        "tPMI_21": row.get("tPMI_21"),
    }


def expected_head_type(rel: str, pair: dict) -> str | None:
    types = {pair["type1"], pair["type2"]}
    if types == {"rx", "dx"} and rel in RX_AS_CODEA:
        return "rx"
    if types == {"px", "dx"} and rel in PX_AS_CODEA:
        return "px"
    if types == {"px", "rx"} and rel in PX_AS_CODEA:
        return "px"
    return None


def repair_direction(rel: str, head: str, tail: str, pair: dict, catalog: dict) -> tuple[str, str] | None:
    ids = {pair["code1"], pair["code2"]}
    if {head, tail} != ids or head == tail:
        return None
    key = type_key(pair["type1"], pair["type2"])
    if rel in SYMMETRIC_LABELS.get(key, set()):
        return head, tail
    want = expected_head_type(rel, pair)
    if want is None:
        return head, tail
    if catalog[head]["type"] == want:
        return head, tail
    if catalog[tail]["type"] == want:
        return tail, head
    return None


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
    generated_at = datetime.now(timezone.utc).isoformat()

    logger.info("=== Stage 1: Load ===")
    visits = load_jsonl(config.visits)
    codes = load_jsonl(config.codes)
    write_jsonl(run_dir / "loaded_visits.jsonl", visits)
    write_jsonl(run_dir / "loaded_codes.jsonl", codes)
    catalog = {row["id"]: row for row in codes}
    patients = {row["patient_id"] for row in visits}
    logger.info("patients=%d visits=%d codes=%d", len(patients), len(visits), len(codes))

    logger.info("=== Stage 2: Evidence extraction ===")
    pair_stats, marginals = extract_pair_stats(visits, codes, config.alpha)
    write_jsonl(run_dir / "code_marginals.jsonl", marginals)
    write_jsonl(run_dir / "pair_stats.jsonl", pair_stats)
    logger.info("candidate_pairs=%d", len(pair_stats))

    logger.info("=== Stage 3: Evidence filtering ===")
    decisions = []
    kept = []
    for row in pair_stats:
        ok, reason = pair_passes(
            row,
            min_support=config.min_support,
            max_p_value=config.max_p_value,
            min_pmi=config.min_pmi,
        )
        decisions.append({
            "code1": row["code1"],
            "code2": row["code2"],
            "kept": ok,
            "reason": reason,
            "best_pmi": max(
                [v for v in (row.get("PMI_12"), row.get("PMI_21"), row.get("tPMI_12"), row.get("tPMI_21")) if v is not None],
                default=None,
            ),
        })
        if ok:
            kept.append(row)
            logger.info("keep %s-%s via %s", row["code1"], row["code2"], reason)
        else:
            logger.info("drop %s-%s (%s)", row["code1"], row["code2"], reason)
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)
    kept.sort(key=lambda row: max(
        [v for v in (row.get("PMI_12"), row.get("PMI_21"), row.get("tPMI_12"), row.get("tPMI_21")) if v is not None],
        default=-1e9,
    ), reverse=True)
    selected = kept[: config.max_pairs]
    write_jsonl(run_dir / "filtered_pairs.jsonl", selected)
    logger.info("kept=%d selected=%d dropped=%d", len(kept), len(selected), len(pair_stats) - len(kept))

    type_counts = {"dx": 0, "rx": 0, "px": 0}
    for row in codes:
        type_counts[row["type"]] = type_counts.get(row["type"], 0) + 1
    induce_tmpl = load_text_prompt(config.project_root, "induce_relation")

    logger.info("=== Stage 4: LLM relation induction ===")
    raw_edges = []
    for row in selected:
        c1, c2 = catalog[row["code1"]], catalog[row["code2"]]
        prompt = fill(
            induce_tmpl,
            TOTAL_CODES=len(codes),
            DX_COUNT=type_counts.get("dx", 0),
            RX_COUNT=type_counts.get("rx", 0),
            PX_COUNT=type_counts.get("px", 0),
            DOMAIN_DESC=config.domain_desc,
            CODE1_ID=row["code1"],
            CODE1_NAME=c1["name"],
            CODE1_PARENT=c1.get("parent_name", ""),
            CODE1_TYPE_DIS=TYPE_DIS[c1["type"]],
            P_CODE1=fmt(row["p_code1"]),
            CODE2_ID=row["code2"],
            CODE2_NAME=c2["name"],
            CODE2_PARENT=c2.get("parent_name", ""),
            CODE2_TYPE_DIS=TYPE_DIS[c2["type"]],
            P_CODE2=fmt(row["p_code2"]),
            P_CO_12=fmt(row.get("P_co_12")),
            PMI_12=fmt(row.get("PMI_12")),
            PVAL_CO_12=fmt(row.get("p_co_12")),
            SP_P_CO_12=row.get("support_p_co_12"),
            SP_PMI_CO_12=row.get("support_pmi_co_12"),
            P_CO_21=fmt(row.get("P_co_21")),
            PMI_21=fmt(row.get("PMI_21")),
            PVAL_CO_21=fmt(row.get("p_co_21")),
            SP_P_CO_21=row.get("support_p_co_21"),
            SP_PMI_CO_21=row.get("support_pmi_co_21"),
            P_TEMP_12=fmt(row.get("P_temp_12")),
            TPMI_12=fmt(row.get("tPMI_12")),
            PVAL_TEMP_12=fmt(row.get("p_temp_12")),
            SP_P_TEMP_12=row.get("support_p_temp_12"),
            SP_PMI_TEMP_12=row.get("support_pmi_temp_12"),
            P_TEMP_21=fmt(row.get("P_temp_21")),
            TPMI_21=fmt(row.get("tPMI_21")),
            PVAL_TEMP_21=fmt(row.get("p_temp_21")),
            SP_P_TEMP_21=row.get("support_p_temp_21"),
            SP_PMI_TEMP_21=row.get("support_pmi_temp_21"),
            UNORDERED_TYPE=f"{row['type1']}↔{row['type2']}",
            REL_BLOCK=relation_block(row["type1"], row["type2"]),
        )
        raw = chat(
            client,
            prompt=prompt,
            name=f"rel_{row['code1']}_{row['code2']}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        rec = {"code1": row["code1"], "code2": row["code2"], "type1": row["type1"], "type2": row["type2"], "raw": raw}
        try:
            parsed = parse_relation(raw)
            rec.update(parsed)
            rec["parse_ok"] = True
            logger.info("pair %s-%s -> %s conf=%s", row["code1"], row["code2"], parsed["predicted_relationship"], parsed["confidence"])
        except Exception as exc:  # noqa: BLE001
            rec["parse_ok"] = False
            rec["parse_error"] = str(exc)
            logger.info("parse fail %s-%s: %s", row["code1"], row["code2"], exc)
        rec["stats"] = eight_metrics(row)
        raw_edges.append(rec)
    write_jsonl(run_dir / "relation_raw.jsonl", raw_edges)

    logger.info("=== Stage 5: Node descriptions ===")
    node_ids = sorted({row["code1"] for row in selected} | {row["code2"] for row in selected})
    desc_tmpl = load_text_prompt(config.project_root, "node_description")
    p_map = {row["id"]: row["p_code"] for row in marginals}
    node_raw = []
    descriptions = {}
    ds_context = "ICU+inpatient EHR; visit-level codes; adult population; visit = one hospitalization"
    for code_id in node_ids:
        meta = catalog[code_id]
        prompt = fill(
            desc_tmpl,
            TARGET_WORDS=config.target_words,
            CODE_ID=code_id,
            CODE_LABEL=meta["name"],
            TYPE_HINT=TYPE_HINT[meta["type"]],
            P_CODE=fmt(p_map.get(code_id), 6),
            DS_CONTEXT=ds_context,
            GUIDANCE=GUIDANCE[meta["type"]],
            CODE_TYPE=meta["type"],
        )
        raw = chat(
            client,
            prompt=prompt,
            name=f"desc_{code_id}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        rec = {"id": code_id, "raw": raw}
        try:
            desc = parse_description(raw)
            rec["description"] = desc
            rec["parse_ok"] = True
            descriptions[code_id] = desc
            logger.info("desc %s chars=%d", code_id, len(desc))
        except Exception as exc:  # noqa: BLE001
            rec["parse_ok"] = False
            rec["parse_error"] = str(exc)
            descriptions[code_id] = meta["name"]
            logger.info("desc parse fail %s: %s", code_id, exc)
        node_raw.append(rec)
    write_jsonl(run_dir / "node_desc_raw.jsonl", node_raw)

    logger.info("=== Stage 6: Post-process + enrich ===")
    post = []
    final_edges = []
    for rec in raw_edges:
        decision = {"code1": rec["code1"], "code2": rec["code2"], "keep": False}
        if not rec.get("parse_ok"):
            decision["reason"] = "parse_fail"
            post.append(decision)
            continue
        rel = rec["predicted_relationship"]
        allowed = allowed_labels(rec["type1"], rec["type2"])
        if rel not in allowed:
            decision["reason"] = f"invalid_label:{rel}"
            post.append(decision)
            logger.info("drop invalid label %s %s-%s", rel, rec["code1"], rec["code2"])
            continue
        if rel in ABSTAIN:
            decision["reason"] = rel
            post.append(decision)
            logger.info("drop abstain %s %s-%s", rel, rec["code1"], rec["code2"])
            continue
        head, triple_rel, tail = rec["KG_triple"]
        if triple_rel != rel:
            triple_rel = rel
        pair = {"code1": rec["code1"], "code2": rec["code2"], "type1": rec["type1"], "type2": rec["type2"]}
        repaired = repair_direction(rel, head, tail, pair, catalog)
        if repaired is None:
            decision["reason"] = "directionality"
            post.append(decision)
            logger.info("drop directionality %s-%s triple=%s", rec["code1"], rec["code2"], rec["KG_triple"])
            continue
        if repaired != (head, tail):
            logger.info("repair direction %s-%s %s -> %s", rec["code1"], rec["code2"], (head, tail), repaired)
            head, tail = repaired
        if rec["confidence"] < config.min_confidence:
            decision["reason"] = "low_confidence"
            post.append(decision)
            logger.info("drop low confidence %s-%s conf=%s", rec["code1"], rec["code2"], rec["confidence"])
            continue
        edge = {
            "head": head,
            "relation": rel,
            "tail": tail,
            "confidence": rec["confidence"],
            "reasoning": rec.get("reasoning", ""),
            "code1": rec["code1"],
            "code2": rec["code2"],
            "type1": rec["type1"],
            "type2": rec["type2"],
            **rec["stats"],
            "head_description": descriptions.get(head, catalog[head]["name"]),
            "tail_description": descriptions.get(tail, catalog[tail]["name"]),
            "model": config.model,
            "generated_at": generated_at,
        }
        decision["keep"] = True
        decision["reason"] = "kept"
        decision["relation"] = rel
        post.append(decision)
        final_edges.append(edge)
        logger.info("keep edge %s -[%s]-> %s", head, rel, tail)
    write_jsonl(run_dir / "postprocess.jsonl", post)

    final_nodes = []
    used = sorted({e["head"] for e in final_edges} | {e["tail"] for e in final_edges})
    for code_id in used:
        meta = catalog[code_id]
        final_nodes.append({
            "id": code_id,
            "type": meta["type"],
            "name": meta["name"],
            "p_code": p_map.get(code_id),
            "description": descriptions.get(code_id, meta["name"]),
            "model": config.model,
            "generated_at": generated_at,
        })
    write_jsonl(run_dir / "final_nodes.jsonl", final_nodes)
    write_jsonl(run_dir / "final_edges.jsonl", final_edges)
    write_jsonl(run_dir / "final.jsonl", final_edges)
    summary = {
        "patients": len(patients),
        "visits": len(visits),
        "codes": len(codes),
        "candidate_pairs": len(pair_stats),
        "filtered_pairs": len(kept),
        "selected_pairs": len(selected),
        "raw_edges": len(raw_edges),
        "final_nodes": len(final_nodes),
        "final_edges": len(final_edges),
        "model": config.model,
        "alpha": config.alpha,
        "min_support": config.min_support,
        "max_p_value": config.max_p_value,
        "min_pmi": config.min_pmi,
        "min_confidence": config.min_confidence,
        "artifacts": [
            "loaded_visits.jsonl",
            "loaded_codes.jsonl",
            "code_marginals.jsonl",
            "pair_stats.jsonl",
            "filter_decisions.jsonl",
            "filtered_pairs.jsonl",
            "relation_raw.jsonl",
            "node_desc_raw.jsonl",
            "postprocess.jsonl",
            "final_nodes.jsonl",
            "final_edges.jsonl",
            "final.jsonl",
            "run_summary.json",
            "run.log",
        ],
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("final_edges=%d run_dir=%s", len(final_edges), run_dir)
    return 0 if final_edges else 1


if __name__ == "__main__":
    raise SystemExit(main())
