#!/usr/bin/env python3
"""DualAlign: persona- and trajectory-aligned synthetic clinical notes."""

from __future__ import annotations

import argparse
import logging
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.io_utils import fill, load_json, load_text_prompt, write_json, write_jsonl
from lib.parse import as_list, extract_json
from lib.sample import sample_keywords, sample_persona, split_sentences, stage_for_year, weighted_choice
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
    rng = random.Random(config.seed)
    client = make_client()
    llm = dict(
        model=config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        reasoning=config.reasoning,
        print_llm_io=args.print_llm_io,
    )
    now = datetime.now(timezone.utc).isoformat()

    logger.info("=== Stage 1: Load tables ===")
    tables = load_json(config.tables)
    write_json(run_dir / "loaded_tables.json", {"keys": sorted(tables), "lexicon_categories": sorted(tables["lexicon"])})
    logger.info("tables keys=%s", sorted(tables))

    logger.info("=== Stage 2: Persona sampling ===")
    personas = [sample_persona(rng, tables, i) for i in range(config.n_patients)]
    write_jsonl(run_dir / "personas.jsonl", personas)
    for persona in personas:
        logger.info("persona %s sex=%s race=%s risks=%s", persona["patient_id"], persona["sex"], persona["race"], persona["risk_factors"])

    logger.info("=== Stage 3: Temporal alignment ===")
    visits = []
    years = list(tables["years"])
    for persona in personas:
        if config.visits_per_patient >= len(years):
            chosen_years = years
        elif config.visits_per_patient == 2:
            chosen_years = [years[0], years[-1]]
        else:
            chosen_years = years[-config.visits_per_patient :]
        for year in chosen_years:
            window = "early" if year <= -6 else "mid" if year <= -2 else "late"
            visit_type = weighted_choice(rng, tables["visit_types"][window])["value"]
            visits.append(
                {
                    "patient_id": persona["patient_id"],
                    "year_to_dx": year,
                    "window": window,
                    "stage": stage_for_year(year),
                    "visit_type": visit_type,
                }
            )
            logger.info("visit %s year=%s type=%s stage=%s", persona["patient_id"], year, visit_type, stage_for_year(year))
    write_jsonl(run_dir / "visits.jsonl", visits)

    logger.info("=== Stage 4: Keyword sampling ===")
    plans = []
    for visit in visits:
        keywords = sample_keywords(rng, tables, int(visit["year_to_dx"]), config.density, config.keyword_cap)
        plans.append({**visit, "keywords": keywords})
        logger.info("keywords %s year=%s %s", visit["patient_id"], visit["year_to_dx"], [k["keyword"] for k in keywords])
    write_jsonl(run_dir / "keyword_plans.jsonl", plans)

    logger.info("=== Stage 5: Note generation ===")
    note_prompt = load_text_prompt(config.project_root, "generate_note")
    persona_by = {p["patient_id"]: p for p in personas}
    notes = []
    for i, plan in enumerate(plans):
        persona = persona_by[plan["patient_id"]]
        raw = chat(
            client,
            prompt=fill(
                note_prompt,
                age=persona["age"],
                sex=persona["sex"],
                race=persona["race"],
                risks=", ".join(persona["risk_factors"]) or "none recorded",
                visit_type=plan["visit_type"],
                year=plan["year_to_dx"],
                stage=plan["stage"],
                keywords=", ".join(item["keyword"] for item in plan["keywords"]),
            ),
            name=f"note:{i}",
            **llm,
        )
        notes.append({**plan, "note": raw.strip(), "note_id": f"note-{i+1}"})
        logger.info("note %s chars=%d", f"note-{i+1}", len(raw))
    write_jsonl(run_dir / "notes.jsonl", notes)

    logger.info("=== Stage 6: Sentence annotation ===")
    annotate_prompt = load_text_prompt(config.project_root, "annotate")
    allowed = set(tables["annotation_labels"])
    annotations = []
    final_rows = []
    for note in notes:
        sentences = split_sentences(note["note"])
        raw = chat(
            client,
            prompt=fill(annotate_prompt, sentences="\n".join(f"- {s}" for s in sentences)),
            name=f"annotate:{note['note_id']}",
            **llm,
        )
        try:
            items = as_list(extract_json(raw))
        except Exception:  # noqa: BLE001
            items = []
        labeled = []
        for item in items:
            if not isinstance(item, dict):
                continue
            label = str(item.get("label") or "none").strip().lower()
            sentence = str(item.get("sentence") or "").strip()
            if not sentence:
                continue
            labeled.append({"sentence": sentence, "label": label})
            if label in allowed and not re.search(
                r"^(continue|refer|schedule|initiate|start|follow[- ]up|advise|encourage|simplify|safety counseling)\b",
                sentence,
                flags=re.I,
            ):
                final_rows.append(
                    {
                        "id": f"{note['note_id']}-{len(final_rows)+1}",
                        "patient_id": note["patient_id"],
                        "note_id": note["note_id"],
                        "sentence": sentence,
                        "label": label,
                        "year_to_dx": note["year_to_dx"],
                        "visit_type": note["visit_type"],
                        "model": config.model,
                        "generated_at": now,
                    }
                )
        annotations.append({"note_id": note["note_id"], "sentences": labeled})
        logger.info("annotate %s labeled=%d kept=%d", note["note_id"], len(labeled), sum(1 for x in labeled if x["label"] in allowed))
    write_jsonl(run_dir / "annotations.jsonl", annotations)
    write_jsonl(run_dir / "final.jsonl", final_rows)
    write_json(
        run_dir / "run_summary.json",
        {
            "patients": len(personas),
            "visits": len(visits),
            "notes": len(notes),
            "final": len(final_rows),
            "model": config.model,
            "density": config.density,
        },
    )
    logger.info("done final=%d run_dir=%s", len(final_rows), run_dir)
    return 0 if final_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
