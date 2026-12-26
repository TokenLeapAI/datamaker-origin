#!/usr/bin/env python3
"""AnnoHID: LLM NER pre-annotation, review stand-in, 3-step MCN, SNOMED mapping."""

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

from lib.config import bind_run_output_dir, load_config
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.ner import verify_entities
from lib.parse import MCN_TYPES, extract_json
from lib.snomed import search_snomed_candidates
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


def as_entity_list(payload) -> list[dict]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        for key in ("entities", "accepted", "items"):
            if isinstance(payload.get(key), list):
                return [x for x in payload[key] if isinstance(x, dict)]
    return []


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
    now = datetime.now(timezone.utc).isoformat()
    ner_tmpl = load_text_prompt(config.project_root, "ner")
    review_tmpl = load_text_prompt(config.project_root, "review")
    mcn_tmpl = load_text_prompt(config.project_root, "mcn")
    mcn_review_tmpl = load_text_prompt(config.project_root, "mcn_review")

    logger.info("=== Stage 1: Load ===")
    docs = load_jsonl(config.documents)
    write_jsonl(run_dir / "loaded.jsonl", docs)
    logger.info("loaded %d documents", len(docs))

    logger.info("=== Stage 2: LLM NER pre-annotation ===")
    ner_raw = []
    for doc in docs:
        raw = chat(
            client,
            prompt=fill(ner_tmpl, text=doc["text"]),
            name=f"ner:{doc['id']}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        try:
            ents = as_entity_list(extract_json(raw))
        except Exception as exc:  # noqa: BLE001
            logger.warning("NER parse fail %s: %s", doc["id"], exc)
            ents = []
        rec = {**doc, "entities": ents, "raw_response": raw}
        ner_raw.append(rec)
        logger.info("NER %s entities=%d", doc["id"], len(ents))
    write_jsonl(run_dir / "ner_raw.jsonl", ner_raw)

    logger.info("=== Stage 3: Span verification ===")
    verified, dropped_all = [], []
    for row in ner_raw:
        kept, dropped = verify_entities(row["text"], row["entities"])
        verified.append({**row, "entities": kept})
        for item in dropped:
            dropped_all.append({"id": row["id"], **item})
        logger.info("verified %s kept=%d dropped=%d", row["id"], len(kept), len(dropped))
    write_jsonl(run_dir / "ner_verified.jsonl", verified)
    write_jsonl(run_dir / "ner_dropped.jsonl", dropped_all)

    logger.info("=== Stage 4: NER review stand-in ===")
    reviewed = []
    for row in verified:
        raw = chat(
            client,
            prompt=fill(review_tmpl, text=row["text"], entities=json.dumps(row["entities"], ensure_ascii=False)),
            name=f"review:{row['id']}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        try:
            accepted = as_entity_list(extract_json(raw))
        except Exception as exc:  # noqa: BLE001
            logger.warning("review parse fail %s: %s; keeping verified spans", row["id"], exc)
            accepted = row["entities"]
        kept, _ = verify_entities(row["text"], accepted or row["entities"])
        prior = {(e["start_offset"], e["end_offset"], e["entity_type"]): e for e in row["entities"]}
        merged = []
        for ent in kept:
            old = prior.get((ent["start_offset"], ent["end_offset"], ent["entity_type"]), {})
            if not ent.get("confidence"):
                ent["confidence"] = float(old.get("confidence") or 0.0)
            if not ent.get("reasoning"):
                ent["reasoning"] = old.get("reasoning") or ""
            merged.append(ent)
        reviewed.append({**row, "entities": merged, "review_raw": raw})
        logger.info("reviewed %s entities=%d", row["id"], len(kept))
    write_jsonl(run_dir / "ner_reviewed.jsonl", reviewed)

    logger.info("=== Stage 5: Three-step MCN ===")
    mcn_rows = []
    for row in reviewed:
        targets = [e for e in row["entities"] if e["entity_type"] in MCN_TYPES]
        mapping = {}
        if targets:
            raw = chat(
                client,
                prompt=fill(
                    mcn_tmpl,
                    context=row["text"][:200],
                    entities=json.dumps(
                        [{"text": e["text"], "entity_type": e["entity_type"]} for e in targets],
                        ensure_ascii=False,
                    ),
                ),
                name=f"mcn:{row['id']}",
                model=config.model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            try:
                items = as_entity_list(extract_json(raw))
            except Exception as exc:  # noqa: BLE001
                logger.warning("MCN parse fail %s: %s", row["id"], exc)
                items = []
            for item in items:
                mapping[str(item.get("text") or "").lower()] = item
        enriched = []
        for ent in row["entities"]:
            extra = mapping.get(ent["text"].lower(), {})
            enriched.append(
                {
                    **ent,
                    "english": extra.get("english") or "",
                    "formal": extra.get("formal") or "",
                    "search_term": extra.get("search_term") or extra.get("formal") or extra.get("english") or ent["text"],
                }
            )
        mcn_rows.append({**row, "entities": enriched})
        logger.info("MCN %s mapped_candidates=%d", row["id"], len(targets))
    write_jsonl(run_dir / "mcn_raw.jsonl", mcn_rows)

    logger.info("=== Stage 6: SNOMED mapping ===")
    mapped_rows = []
    for row in mcn_rows:
        ents = []
        for ent in row["entities"]:
            mapped = dict(ent)
            if ent["entity_type"] in MCN_TYPES:
                hits = search_snomed_candidates(
                    ent.get("search_term") or "",
                    ent.get("formal") or "",
                    ent.get("english") or "",
                    ent["text"],
                )
                mapped["snomed_candidates"] = hits
                top = hits[0] if hits else {}
                mapped["snomed_id"] = top.get("conceptId") or ""
                mapped["snomed_term"] = top.get("preferredTerm") or top.get("fsn") or ""
                mapped["snomed_source"] = top.get("source") or ""
            ents.append(mapped)
        mapped_rows.append({**row, "entities": ents})
        logger.info("snomed %s mapped=%d", row["id"], sum(1 for e in ents if e.get("snomed_id")))
    write_jsonl(run_dir / "snomed_mapped.jsonl", mapped_rows)

    logger.info("=== Stage 7: MCN review stand-in ===")
    final_rows = []
    for row in mapped_rows:
        payload = []
        for ent in row["entities"]:
            if ent["entity_type"] not in MCN_TYPES:
                continue
            payload.append(
                {
                    "text": ent["text"],
                    "entity_type": ent["entity_type"],
                    "formal": ent.get("formal") or "",
                    "search_term": ent.get("search_term") or "",
                    "candidates": [
                        {"conceptId": c.get("conceptId"), "preferredTerm": c.get("preferredTerm"), "fsn": c.get("fsn")}
                        for c in (ent.get("snomed_candidates") or [])
                    ],
                }
            )
        decisions = {}
        if payload:
            raw = chat(
                client,
                prompt=fill(mcn_review_tmpl, text=row["text"], entities=json.dumps(payload, ensure_ascii=False)),
                name=f"mcn_review:{row['id']}",
                model=config.model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            try:
                items = as_entity_list(extract_json(raw))
            except Exception as exc:  # noqa: BLE001
                logger.warning("MCN review parse fail %s: %s; keeping API top hit", row["id"], exc)
                items = []
            for item in items:
                decisions[str(item.get("text") or "").lower()] = item
        ents = []
        for ent in row["entities"]:
            mapped = dict(ent)
            decision = decisions.get(ent["text"].lower(), {})
            chosen_id = str(decision.get("snomed_id") or "").strip()
            allowed = {str(c.get("conceptId")) for c in (ent.get("snomed_candidates") or [])}
            if chosen_id and chosen_id in allowed:
                mapped["snomed_id"] = chosen_id
                mapped["snomed_term"] = decision.get("snomed_term") or mapped.get("snomed_term") or ""
                mapped["mcn_review"] = decision.get("decision") or "accept"
            elif ent["entity_type"] in MCN_TYPES:
                mapped["mcn_review"] = "keep_top" if mapped.get("snomed_id") else "unmapped"
            mapped.pop("snomed_candidates", None)
            ents.append(mapped)
        final_rows.append(
            {
                "id": row["id"],
                "source": row.get("source"),
                "text": row["text"],
                "entities": ents,
                "model": config.model,
                "generated_at": now,
            }
        )
        logger.info("final %s entities=%d", row["id"], len(ents))
    write_jsonl(run_dir / "final.jsonl", final_rows)
    write_json(
        run_dir / "run_summary.json",
        {
            "loaded": len(docs),
            "final": len(final_rows),
            "entities": sum(len(r["entities"]) for r in final_rows),
            "model": config.model,
            "artifacts": [
                "loaded.jsonl",
                "ner_raw.jsonl",
                "ner_verified.jsonl",
                "ner_dropped.jsonl",
                "ner_reviewed.jsonl",
                "mcn_raw.jsonl",
                "snomed_mapped.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final_rows), run_dir)
    return 0 if final_rows and any(r["entities"] for r in final_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
