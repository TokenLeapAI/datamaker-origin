#!/usr/bin/env python3
"""RAGEval: schema-based RAG evaluation data synthesis (minimal quick run)."""

from __future__ import annotations

import argparse
import copy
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
from lib.io_utils import load_json, load_jsonl, load_prompt, write_json, write_jsonl
from lib.parse import as_list, extract_json, field, numbered_sentences, parse_keypoints
from common_lib.llm import make_client


def fill(template: str, **kwargs) -> str:
    out = template
    for key, value in kwargs.items():
        out = out.replace("{" + key + "}", str(value))
    return out

logger = logging.getLogger(__name__)

CITIES = [
    "Springfield", "Riverton", "Clearwater", "Sunnyvale", "Greenfield", "Fairview",
    "Hillcrest", "Brookside", "Lakewood", "Cedarwood", "Ridgewood", "Roseville",
]
SURNAMES = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis"]
INITIALS = list("ABCDEFGHJKLMNPQRSTUVWXYZ")
MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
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
    config.run_log.write_text("", encoding="utf-8")
    file_handler = logging.FileHandler(config.run_log, "a", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(file_handler)




def chat(client, prompt, model, temperature, max_tokens, reasoning, print_llm_io, name):
    last = None
    for attempt in range(3):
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
        if print_llm_io:
            print(f"=== LLM {name} prompt ===\n{prompt}\n=== LLM {name} response ===\n{raw}\n")
            logger.debug("LLM %s prompt:\n%s", name, prompt)
            logger.debug("LLM %s response:\n%s", name, raw)
        return raw
    raise RuntimeError(f"{name} failed: {last}")


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)


def ordinal(day: int) -> str:
    if day == 1:
        return "1st"
    if day == 2:
        return "2nd"
    if day == 3:
        return "3rd"
    return f"{day}th"


def person_name() -> str:
    return random.choice(INITIALS) + ". " + random.choice(SURNAMES)


def rule_fill(schema: dict) -> dict:
    data = copy.deepcopy(schema)
    city = random.choice(CITIES)
    street = random.choice([item for item in CITIES if item != city])
    district = random.choice([item for item in CITIES if item not in {city, street}])
    data.setdefault("courtAndProcuratorate", {})
    data["courtAndProcuratorate"]["court"] = f"{district}, {city}, Court"
    data["courtAndProcuratorate"]["procuratorate"] = f"{district}, {city}, Procuratorate"
    data.setdefault("defendant", {})
    data["defendant"]["name"] = person_name()
    data["defendant"]["gender"] = random.choice(["male", "female"])
    data["defendant"]["birthdate"] = f"{ordinal(random.randint(1, 28))}, {random.choice(MONTHS)}, {random.randint(1960, 2000)}"
    data["defendant"]["residence"] = f"{random.randint(1, 100)}, {street} street, {city}"
    data.setdefault("defenseLawyer", {})
    data["defenseLawyer"]["name"] = person_name()
    data["chiefJudge"] = person_name()
    data["judge"] = person_name()
    data["clerk"] = person_name()
    return data


CANONICAL_TYPES = {
    "factual": "Factual Question",
    "factual question": "Factual Question",
    "multi-hop reasoning": "Multi-hop Reasoning Question",
    "multi-hop reasoning question": "Multi-hop Reasoning Question",
    "summary": "Summarization Question",
    "summarization": "Summarization Question",
    "summarization question": "Summarization Question",
    "multi-document information integration": "Multi-document Information Integration Question",
    "multi-document information integration question": "Multi-document Information Integration Question",
    "multi-document comparison": "Multi-document Comparison Question",
    "multi-document comparison question": "Multi-document Comparison Question",
    "irrelevant": "Irrelevant Unsolvable Question",
    "irrelevant unsolvable question": "Irrelevant Unsolvable Question",
}


def canonical_type(value: str, default: str) -> str:
    key = (value or default).strip().lower()
    return CANONICAL_TYPES.get(key, value or default)


def merge_schema(parsed: dict, fallback: dict) -> dict:
    merged = copy.deepcopy(fallback)
    for key, value in parsed.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_schema(value, merged[key])
        else:
            merged[key] = value
    return merged


def normalize_qa(items: list[dict], default_type: str) -> list[dict]:
    out = []
    for item in items:
        question = field(item, "question", "Question")
        answer = field(item, "answer", "Answer", "ground_truth")
        if not question:
            continue
        row = {
            "question type": canonical_type(field(item, "question type", "question_type", default=default_type), default_type),
            "question": question,
            "answer": answer,
            "ref": item.get("ref", item.get("references", [])),
        }
        if "common point" in item:
            row["common point"] = item["common point"]
        if "court_name" in item:
            row["court_name"] = item["court_name"]
        out.append(row)
    return out


def qra_record(doc_ids, qtype, question, answer, refs, keypoints=None) -> dict:
    return {
        "domain": "Law",
        "language": "en",
        "query": {"query_type": qtype, "content": question},
        "ground_truth": {
            "doc_ids": doc_ids,
            "content": answer,
            "references": refs if isinstance(refs, list) else [refs],
            "keypoints": keypoints or [],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    random.seed(config.seed)
    stamp = datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S")
    run_dir = config.output_dir / stamp
    bind_run_output_dir(config, run_dir)
    setup_logging(config)
    client = make_client()
    prompts = {path.name: load_prompt(_PROJECT, path.name) for path in (_PROJECT / "prompts").glob("*.txt")}

    def llm(prompt: str, name: str, max_tokens: int | None = None) -> str:
        return chat(
            client,
            prompt,
            config.model,
            config.temperature,
            max_tokens or config.max_tokens,
            config.reasoning,
            args.print_llm_io,
            name,
        )

    logger.info("=== Stage 1: Load ===")
    seeds = load_jsonl(config.seeds)
    charges = load_json(config.charges)[: config.n_docs]
    fallback = load_json(config.schema_fallback)
    write_jsonl(run_dir / "loaded_seeds.jsonl", seeds)
    logger.info("loaded %d seeds and %d charges", len(seeds), len(charges))

    logger.info("=== Stage 2: Schema summary ===")
    seed_blob = "\n\n".join(f"{row['id']}: {row['text']}" for row in seeds)
    schema_raw = llm(
        fill(prompts["schema.txt"], domain="legal", article_type="criminal judgment", seeds=seed_blob),
        "schema",
    )
    try:
        schema = extract_json(schema_raw)
        if not isinstance(schema, dict):
            raise ValueError("schema is not an object")
    except Exception as exc:  # noqa: BLE001
        logger.warning("schema parse failed (%s); using fallback", exc)
        schema = fallback
    write_json(run_dir / "schema_raw.json", schema if isinstance(schema, dict) else {"raw": schema_raw})

    logger.info("=== Stage 3: Schema refinement ===")
    refined_raw = llm(
        fill(prompts["schema_refine.txt"], schema=dumps(schema), seeds=seed_blob),
        "schema_refine",
    )
    try:
        refined = extract_json(refined_raw)
        if not isinstance(refined, dict) or len(refined) < 3:
            raise ValueError("refined schema too small")
        schema = merge_schema(refined, fallback)
    except Exception as exc:  # noqa: BLE001
        logger.warning("schema refine failed (%s); using official fallback schema", exc)
        schema = fallback
    write_json(run_dir / "schema.json", schema)

    logger.info("=== Stage 4: Configuration generation ===")
    configs = []
    for idx, charge in enumerate(charges):
        filled = rule_fill(schema if "defendant" in schema else fallback)
        filled.setdefault("criminalFacts", [{"crimeName": "", "details": []}])
        if filled["criminalFacts"]:
            filled["criminalFacts"][0]["crimeName"] = charge["name"]
        raw = llm(
            fill(
                prompts["config.txt"],
                crime_name=charge["name"],
                crime_detail=charge["details"],
                config=dumps(filled),
            ),
            f"config:{idx}",
        )
        try:
            parsed = extract_json(raw)
            if not isinstance(parsed, dict):
                raise ValueError("config is not an object")
        except Exception as exc:  # noqa: BLE001
            logger.warning("config parse failed %s: %s", idx, exc)
            parsed = filled
        parsed["_id"] = f"doc-{idx}"
        parsed["_charge"] = charge["name"]
        parsed["_article"] = charge["details"].splitlines()[0]
        configs.append(parsed)
        logger.info("config %s court=%s", parsed["_id"], parsed.get("courtAndProcuratorate", {}).get("court"))
    write_jsonl(run_dir / "configs.jsonl", configs)

    logger.info("=== Stage 5: Document generation ===")
    documents = []
    for row in configs:
        text = llm(
            fill(
                prompts["document.txt"],
                min_doc_words=config.min_doc_words,
                crime_name=row["_charge"],
                article_no=row["_article"],
                config=dumps({k: v for k, v in row.items() if not k.startswith("_")}),
            ),
            f"document:{row['_id']}",
            max_tokens=max(config.max_tokens, 2500),
        ).strip()
        documents.append({"id": row["_id"], "charge": row["_charge"], "text": text, "config": row})
        logger.info("document %s words=%d", row["_id"], len(text.split()))
    write_jsonl(run_dir / "documents.jsonl", [{"id": d["id"], "charge": d["charge"], "text": d["text"]} for d in documents])

    logger.info("=== Stage 6: Single-document QRA ===")
    single_raw = []
    type_prompts = [
        ("Factual Question", "factual.txt"),
        ("Multi-hop Reasoning Question", "multihop.txt"),
        ("Summarization Question", "summary.txt"),
    ]
    for doc in documents:
        cfg = dumps({k: v for k, v in doc["config"].items() if not k.startswith("_")})
        for qtype, pname in type_prompts:
            raw = llm(fill(prompts[pname], n_questions=1, config=cfg), f"qa:{doc['id']}:{qtype}")
            try:
                items = normalize_qa(as_list(extract_json(raw)), qtype)[:1]
            except Exception as exc:  # noqa: BLE001
                logger.warning("qa parse failed %s %s: %s", doc["id"], qtype, exc)
                items = []
            for item in items:
                item["doc_id"] = doc["id"]
                single_raw.append(item)
                logger.info("qa %s %s: %s", doc["id"], qtype, item["question"][:120])
    write_jsonl(run_dir / "qra_single_raw.jsonl", single_raw)

    logger.info("=== Stage 7: Single-document reference refine ===")
    single_refined = []
    by_doc: dict[str, list[dict]] = {}
    for item in single_raw:
        by_doc.setdefault(item["doc_id"], []).append(item)
    doc_map = {doc["id"]: doc for doc in documents}
    for doc_id, items in by_doc.items():
        raw = llm(
            fill(prompts["single_ref.txt"], doc=doc_map[doc_id]["text"], qa_pairs=dumps(items)),
            f"single_ref:{doc_id}",
        )
        try:
            refined = normalize_qa(as_list(extract_json(raw)), "Factual Question")
        except Exception as exc:  # noqa: BLE001
            logger.warning("single ref parse failed %s: %s", doc_id, exc)
            refined = items
        for item in refined:
            item["doc_id"] = doc_id
            item["doc_ids"] = [doc_id]
            single_refined.append(item)
    write_jsonl(run_dir / "qra_single_refined.jsonl", single_refined)

    logger.info("=== Stage 8: Multi-document QRA ===")
    multi_raw, multi_refined = [], []
    if len(documents) >= 2:
        cfg1 = dumps({k: v for k, v in documents[0]["config"].items() if not k.startswith("_")})
        cfg2 = dumps({k: v for k, v in documents[1]["config"].items() if not k.startswith("_")})
        for qtype, pname in (
            ("Multi-document Information Integration Question", "multi_integration.txt"),
            ("Multi-document Comparison Question", "multi_compare.txt"),
        ):
            raw = llm(fill(prompts[pname], n_questions=1, config_1=cfg1, config_2=cfg2), f"multi:{qtype}")
            try:
                items = normalize_qa(as_list(extract_json(raw)), qtype)[:1]
            except Exception as exc:  # noqa: BLE001
                logger.warning("multi qa parse failed %s: %s", qtype, exc)
                items = []
            multi_raw.extend(items)
        raw = llm(
            fill(
                prompts["multi_ref.txt"],
                doc_1=documents[0]["text"],
                doc_2=documents[1]["text"],
                qa_pairs=dumps(multi_raw),
            ),
            "multi_ref",
        )
        try:
            multi_refined = normalize_qa(as_list(extract_json(raw)), "Multi-document Comparison Question")
        except Exception as exc:  # noqa: BLE001
            logger.warning("multi ref parse failed: %s", exc)
            multi_refined = multi_raw
        for item in multi_refined:
            item["doc_ids"] = [documents[0]["id"], documents[1]["id"]]
    write_jsonl(run_dir / "qra_multi_raw.jsonl", multi_raw)
    write_jsonl(run_dir / "qra_multi_refined.jsonl", multi_refined)

    logger.info("=== Stage 9: Irrelevant questions ===")
    irrelevant = []
    for doc in documents:
        raw = llm(fill(prompts["irrelevant.txt"], n_questions=1, doc=doc["text"]), f"irrelevant:{doc['id']}")
        try:
            items = normalize_qa(as_list(extract_json(raw)), "Irrelevant Unsolvable Question")[:1]
        except Exception as exc:  # noqa: BLE001
            logger.warning("irrelevant parse failed %s: %s", doc["id"], exc)
            items = []
        for item in items:
            item["doc_id"] = doc["id"]
            item["doc_ids"] = [doc["id"]]
            item["answer"] = item.get("answer") or "Unable to answer."
            item["ref"] = item.get("ref") or []
            irrelevant.append(item)
    write_jsonl(run_dir / "qra_irrelevant.jsonl", irrelevant)

    logger.info("=== Stage 10: Sentence-level reference refinement ===")
    indexed = []
    for doc in documents:
        items = [row for row in single_refined + irrelevant if row.get("doc_id") == doc["id"]]
        numbered = numbered_sentences(doc["text"])
        raw = llm(
            fill(prompts["ref_index.txt"], doc=dumps(numbered), qa_pairs=dumps(items)),
            f"ref_index:{doc['id']}",
        )
        try:
            parsed = normalize_qa(as_list(extract_json(raw)), "Factual Question")
        except Exception as exc:  # noqa: BLE001
            logger.warning("ref index parse failed %s: %s", doc["id"], exc)
            parsed = items
        by_question = {row["question"]: row for row in items}
        for item in parsed:
            original = by_question.get(item["question"])
            if original:
                item["question type"] = original.get("question type", item["question type"])
                if not item.get("answer"):
                    item["answer"] = original.get("answer", "")
            item["doc_ids"] = [doc["id"]]
            indexed.append(item)
        missing = [row for row in items if row["question"] not in {p["question"] for p in parsed}]
        for item in missing:
            item["doc_ids"] = [doc["id"]]
            indexed.append(item)
    if multi_refined:
        numbered = {
            documents[0]["id"]: numbered_sentences(documents[0]["text"]),
            documents[1]["id"]: numbered_sentences(documents[1]["text"]),
        }
        raw = llm(
            fill(
                prompts["ref_index.txt"],
                doc=dumps(numbered),
                qa_pairs=dumps(multi_refined),
            ),
            "ref_index:multi",
        )
        try:
            parsed = normalize_qa(as_list(extract_json(raw)), "Multi-document Comparison Question")
        except Exception as exc:  # noqa: BLE001
            logger.warning("multi ref index parse failed: %s", exc)
            parsed = multi_refined
        by_question = {row["question"]: row for row in multi_refined}
        for item in parsed:
            original = by_question.get(item["question"], item)
            item["question type"] = original.get("question type", item["question type"])
            item["doc_ids"] = [documents[0]["id"], documents[1]["id"]]
            indexed.append(item)
    write_jsonl(run_dir / "qra_ref_indices.jsonl", indexed)

    logger.info("=== Stage 11: Filter ===")
    decisions, kept, seen = [], [], set()
    for item in indexed:
        question = (item.get("question") or "").strip()
        qtype = item.get("question type", "")
        refs = item.get("ref") or []
        reason = "keep"
        keep = True
        if not question:
            keep, reason = False, "empty_question"
        elif question.lower() in seen:
            keep, reason = False, "duplicate"
        elif "irrelevant" not in qtype.lower() and (not refs or refs == [""]):
            keep, reason = False, "missing_reference"
        if keep:
            seen.add(question.lower())
            kept.append(item)
        decisions.append({"question": question, "keep": keep, "reason": reason})
        logger.info("%s %s", reason, question[:100])
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)
    write_jsonl(run_dir / "qra_filtered.jsonl", kept)

    logger.info("=== Stage 12: Keypoints ===")
    final = []
    for idx, item in enumerate(kept):
        raw = llm(
            fill(prompts["keypoint.txt"], question=item["question"], ground_truth=item.get("answer", "")),
            f"keypoint:{idx}",
            max_tokens=512,
        )
        points = parse_keypoints(raw)
        if not points:
            points = [item.get("answer", "")][:1]
        rec = qra_record(
            item.get("doc_ids") or [item.get("doc_id")],
            item.get("question type", ""),
            item["question"],
            item.get("answer", ""),
            item.get("ref") or [],
            points,
        )
        rec["query"]["query_id"] = idx
        final.append(rec)
        logger.info("keypoints %d n=%d", idx, len(points))
    write_jsonl(run_dir / "final.jsonl", final)
    write_json(
        run_dir / "run_summary.json",
        {
            "seeds": len(seeds),
            "configs": len(configs),
            "documents": len(documents),
            "single_raw": len(single_raw),
            "filtered": len(kept),
            "final": len(final),
            "model": config.model,
            "artifacts": [
                "loaded_seeds.jsonl",
                "schema_raw.json",
                "schema.json",
                "configs.jsonl",
                "documents.jsonl",
                "qra_single_raw.jsonl",
                "qra_single_refined.jsonl",
                "qra_multi_raw.jsonl",
                "qra_multi_refined.jsonl",
                "qra_irrelevant.jsonl",
                "qra_ref_indices.jsonl",
                "filter_decisions.jsonl",
                "qra_filtered.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final), run_dir)


if __name__ == "__main__":
    main()
