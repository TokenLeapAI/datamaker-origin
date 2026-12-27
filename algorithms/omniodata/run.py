#!/usr/bin/env python3
"""OmniOData: execution-validated Text-to-OData synthesis."""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import re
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
from lib.odata import execute, normalize_result
from lib.parse import as_dict, extract_json
from lib.schema import build_service, schema_text
from common_lib.llm import make_client

logger = logging.getLogger(__name__)

COMPLEXITIES = [
    ("Atomic", "Use elementary $filter, $select, and/or pagination on one entity set."),
    ("Composite", "Use boolean logic or string functions and a single $expand."),
    ("Extended", "Use a lambda any/all predicate and/or multi-level navigation."),
    ("Reasoning-Intensive", "Use $apply aggregation and at least one $expand."),
]
STYLES = [
    ("Formal", "standardized professional vocabulary"),
    ("Colloquial", "informal conversational phrasing"),
    ("Imperative", "direct functional commands"),
    ("Interrogative", "explicit information seeking"),
    ("Descriptive", "context-heavy narratives"),
    ("Concise", "minimalist shorthand"),
    ("Vague", "underspecified or ambiguous intent"),
    ("Metaphorical", "figurative expressions"),
    ("Multi-turn", "context-dependent dialogue fragments"),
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


def bow(text: str) -> Counter:
    return Counter(re.findall(r"[a-z0-9]+", (text or "").lower()))


def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(a[k] * b[k] for k in a if k in b)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return 0.0 if na == 0 or nb == 0 else dot / (na * nb)


def centroid_pick(candidates: list[dict]) -> dict:
    vecs = [bow(c["question"]) for c in candidates]
    best_i, best_score = 0, -1.0
    for i, vec in enumerate(vecs):
        score = sum(cosine(vec, other) for j, other in enumerate(vecs) if j != i) / max(1, len(vecs) - 1)
        if score > best_score:
            best_i, best_score = i, score
    chosen = dict(candidates[best_i])
    chosen["centroid_score"] = best_score
    return chosen


def extract_answer_query(raw: str) -> str:
    m = re.search(r"<answer>\s*(.*?)\s*</answer>", raw or "", re.S | re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"(/[A-Za-z][A-Za-z0-9_]*\?[^\s<]+)", raw or "")
    return m.group(1).strip() if m else ""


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
    rng = random.Random(7)
    now = datetime.now(timezone.utc).isoformat()
    prompts = {name: load_text_prompt(config.project_root, name) for name in ("query", "critic", "question", "cot")}

    logger.info("=== Stage 1: Load ===")
    tables = load_jsonl(config.tables)
    write_jsonl(run_dir / "loaded.jsonl", tables)
    logger.info("loaded %d tables", len(tables))

    logger.info("=== Stage 2: OData service creation ===")
    services = [build_service(t) for t in tables]
    write_jsonl(
        run_dir / "services.jsonl",
        [
            {
                "id": s["id"],
                "domain": s["domain"],
                "context": s["context"],
                "entities": {k: {"key": v["key"], "properties": v["properties"], "n_rows": len(v["rows"])} for k, v in s["entities"].items()},
                "navigations": s["navigations"],
            }
            for s in services
        ],
    )
    for svc in services:
        logger.info("service %s domain=%s entities=%d navs=%d", svc["id"], svc["domain"], len(svc["entities"]), len(svc["navigations"]))

    logger.info("=== Stage 3: Structural query synthesis ===")
    raw_queries = []
    for svc in services:
        schema = schema_text(svc)
        chosen = COMPLEXITIES[: config.queries_per_service]
        for complexity, criteria in chosen:
            raw = chat(
                client,
                prompt=fill(prompts["query"], schema=schema, criteria=criteria, complexity=complexity),
                name=f"query:{svc['id']}:{complexity}",
                model=config.model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            try:
                payload = as_dict(extract_json(raw))
                query = str(payload.get("query") or "").strip()
            except Exception as exc:  # noqa: BLE001
                logger.warning("query parse fail %s %s: %s", svc["id"], complexity, exc)
                query = ""
            raw_queries.append({"service_id": svc["id"], "complexity": complexity, "query": query, "raw": raw})
            logger.info("query %s %s %s", svc["id"], complexity, query[:80])
    write_jsonl(run_dir / "queries_raw.jsonl", raw_queries)

    logger.info("=== Stage 4: Service-query alignment ===")
    svc_by_id = {s["id"]: s for s in services}
    aligned, dropped = [], []
    for item in raw_queries:
        svc = svc_by_id[item["service_id"]]
        query = item["query"]
        result = execute(svc, query) if query else {"ok": False, "error": "empty query", "result": []}
        attempts = [{"query": query, "ok": result["ok"], "error": result["error"]}]
        for retry in range(config.align_retries):
            if result["ok"]:
                break
            raw = chat(
                client,
                prompt=fill(prompts["critic"], schema=schema_text(svc), query=query, error=result["error"]),
                name=f"critic:{item['service_id']}:{item['complexity']}:{retry+1}",
                model=config.model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            try:
                query = str(as_dict(extract_json(raw)).get("query") or query).strip()
            except Exception as exc:  # noqa: BLE001
                logger.warning("critic parse fail %s: %s", item["service_id"], exc)
            result = execute(svc, query)
            attempts.append({"query": query, "ok": result["ok"], "error": result["error"]})
            logger.info("align retry %s ok=%s err=%s", item["service_id"], result["ok"], result["error"])
        rec = {**item, "query": query, "execution": result, "attempts": attempts}
        if result["ok"]:
            aligned.append(rec)
        else:
            dropped.append(rec)
            logger.info("drop unaligned %s %s", item["service_id"], item["complexity"])
    write_jsonl(run_dir / "aligned.jsonl", aligned)
    write_jsonl(run_dir / "align_dropped.jsonl", dropped)

    logger.info("=== Stage 5: Stylized question synthesis ===")
    questions = []
    for item in aligned:
        svc = svc_by_id[item["service_id"]]
        styles = rng.sample(STYLES, k=min(config.question_styles, len(STYLES)))
        cands = []
        for style, help_text in styles:
            raw = chat(
                client,
                prompt=fill(
                    prompts["question"],
                    style=style,
                    style_help=help_text,
                    schema=schema_text(svc),
                    query=item["query"],
                ),
                name=f"question:{item['service_id']}:{style}",
                model=config.model,
                temperature=config.question_temperature,
                max_tokens=min(config.max_tokens, 512),
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            try:
                q = str(as_dict(extract_json(raw)).get("question") or "").strip()
            except Exception as exc:  # noqa: BLE001
                logger.warning("question parse fail %s: %s", item["service_id"], exc)
                q = ""
            if q:
                cands.append({"style": style, "question": q})
        if not cands:
            logger.info("no questions for %s", item["service_id"])
            continue
        chosen = centroid_pick(cands)
        questions.append({**item, "candidates": cands, "question": chosen["question"], "style": chosen["style"], "centroid_score": chosen["centroid_score"]})
        logger.info("question %s style=%s n=%d", item["service_id"], chosen["style"], len(cands))
    write_jsonl(run_dir / "questions.jsonl", questions)

    logger.info("=== Stage 6: CoT generation and execution vote ===")
    cot_rows, final_rows = [], []
    eval_service = services[-1]["id"] if services else ""
    for idx, item in enumerate(questions, start=1):
        svc = svc_by_id[item["service_id"]]
        gold = item["execution"]["result"]
        gold_norm = normalize_result(gold)
        samples = []
        for sample_i in range(config.cot_samples):
            raw = chat(
                client,
                prompt=fill(prompts["cot"], schema=schema_text(svc), question=item["question"], query=item["query"]),
                name=f"cot:{item['service_id']}:{sample_i+1}",
                model=config.model,
                temperature=0.7,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            pred_q = extract_answer_query(raw)
            exe = execute(svc, pred_q) if pred_q else {"ok": False, "error": "no query in cot", "result": []}
            samples.append({"cot": raw, "query": pred_q, "ok": exe["ok"], "norm": normalize_result(exe["result"]) if exe["ok"] else "", "error": exe["error"]})
        matching = [s for s in samples if s["ok"] and s["norm"] == gold_norm]
        pool = matching or [s for s in samples if s["ok"]]
        chosen = None
        if pool:
            counts = Counter(s["norm"] for s in pool)
            best_norm = counts.most_common(1)[0][0]
            chosen = next(s for s in pool if s["norm"] == best_norm)
        cot_rows.append({"service_id": item["service_id"], "question": item["question"], "samples": samples, "kept": bool(chosen and chosen["norm"] == gold_norm)})
        if not chosen or chosen["norm"] != gold_norm:
            logger.info("drop cot mismatch %s", item["service_id"])
            continue
        split = "eval" if item["service_id"] == eval_service else "train"
        final_rows.append(
            {
                "id": f"synodata-{idx}",
                "service_id": item["service_id"],
                "split": split,
                "complexity": item["complexity"],
                "style": item["style"],
                "question": item["question"],
                "query": item["query"],
                "cot": chosen["cot"],
                "execution": gold,
                "model": config.model,
                "generated_at": now,
            }
        )
        logger.info("final %s split=%s", item["service_id"], split)
    write_jsonl(run_dir / "cot_raw.jsonl", cot_rows)
    write_jsonl(run_dir / "final.jsonl", final_rows)
    write_json(
        run_dir / "run_summary.json",
        {
            "loaded": len(tables),
            "services": len(services),
            "queries_raw": len(raw_queries),
            "aligned": len(aligned),
            "questions": len(questions),
            "final": len(final_rows),
            "model": config.model,
            "artifacts": [
                "loaded.jsonl",
                "services.jsonl",
                "queries_raw.jsonl",
                "aligned.jsonl",
                "align_dropped.jsonl",
                "questions.jsonl",
                "cot_raw.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final_rows), run_dir)
    return 0 if final_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
