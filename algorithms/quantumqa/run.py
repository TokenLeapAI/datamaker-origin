#!/usr/bin/env python3
"""QuantumQA: task-adaptive synthesis with hybrid verification."""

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
from lib.parse import dedup_texts, extract_json, has_pii, parse_pass_fail
from lib.ses import verify
from common_lib.llm import make_client

logger = logging.getLogger(__name__)

TASK_TYPES = [
    "Multiple Choice",
    "True/False",
    "Fill-in-the-Blank",
    "Short Answer",
    "Problem Solving",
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
        if not raw.strip() and getattr(resp, "reasoning", None):
            raw = str(resp.reasoning)
        if print_llm_io:
            logger.info("=== %s RESPONSE BEGIN ===\n%s\n=== %s RESPONSE END ===", name.upper(), raw, name.upper())
        return raw
    raise RuntimeError(f"{name}: {last}")


def chat_json(client, config, prompt, name, print_llm_io):
    raw = chat(
        client,
        prompt=prompt,
        name=name,
        model=config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        reasoning=config.reasoning,
        print_llm_io=print_llm_io,
    )
    data = extract_json(raw)
    if data is None:
        raw = chat(
            client,
            prompt=prompt + "\nReturn valid JSON only.",
            name=name + "_retry",
            model=config.model,
            temperature=config.temperature,
            max_tokens=max(config.max_tokens, 4096),
            reasoning=config.reasoning,
            print_llm_io=print_llm_io,
        )
        data = extract_json(raw)
    return data, raw


def as_list(data, key: str) -> list:
    if isinstance(data, dict):
        val = data.get(key)
        if isinstance(val, list):
            return val
        if val:
            return [val]
    if isinstance(data, list):
        return data
    return []


def normalize_qa(item: dict, *, qid: str, data_type: str, topic: str, keywords: list) -> dict | None:
    if not isinstance(item, dict):
        return None
    question = str(item.get("question") or "").strip()
    answer = str(item.get("answer") or "").strip()
    if not question or not answer:
        return None
    options = item.get("options") or {}
    if not isinstance(options, dict):
        options = {}
    difficulty = str(item.get("difficulty") or "Undergraduate").strip()
    if difficulty not in {"Undergraduate", "Graduate", "Research"}:
        difficulty = "Undergraduate"
    kws = item.get("keywords") or keywords
    if not isinstance(kws, list):
        kws = keywords
    return {
        "id": qid,
        "data_type": data_type,
        "question": question,
        "options": options,
        "answer": answer,
        "difficulty": difficulty,
        "keywords": [str(k) for k in kws][:6],
        "topic": str(item.get("topic") or topic),
        "cot": "",
    }


def generate_one(client, config, prompts, topic_row, data_type, qid, print_llm_io) -> dict | None:
    prompt = fill(
        prompts["generate_qa"],
        DATA_TYPE=data_type,
        TOPIC=topic_row["topic"],
        KEYWORDS=", ".join(topic_row.get("keywords") or []),
    )
    data, _ = chat_json(client, config, prompt, f"gen_{qid}", print_llm_io)
    if isinstance(data, dict) and isinstance(data.get("item"), dict):
        data = data["item"]
    if isinstance(data, list) and data and isinstance(data[0], dict):
        data = data[0]
    return normalize_qa(
        data if isinstance(data, dict) else {},
        qid=qid,
        data_type=data_type,
        topic=topic_row["topic"],
        keywords=topic_row.get("keywords") or [],
    )


def inject_cot(client, config, prompts, sample, print_llm_io) -> dict:
    prompt = fill(
        prompts["inject_cot"],
        DATA_TYPE=sample["data_type"],
        DIFFICULTY=sample["difficulty"],
        QUESTION=sample["question"],
        ANSWER=sample["answer"],
    )
    data, raw = chat_json(client, config, prompt, f"cot_{sample['id']}", print_llm_io)
    cot = ""
    # Paper: CoT only for complex / Problem Solving; retrieval tasks bypass traces.
    need = sample["data_type"] == "Problem Solving"
    if isinstance(data, dict) and need:
        cot = str(data.get("cot") or "")
    if need and "<think>" not in cot:
        cot = f"<think>{sample['answer']}</think>"
    if not need:
        cot = ""
    out = dict(sample)
    out["cot"] = cot
    out["cot_raw"] = raw[:200]
    return out


def critic_one(client, config, prompts, sample, print_llm_io) -> dict:
    solution = sample["answer"]
    if sample.get("cot"):
        solution = sample["cot"] + "\n" + sample["answer"]
    question = sample["question"]
    options = sample.get("options") or {}
    if options:
        question = question + "\nOptions: " + json.dumps(options, ensure_ascii=False)
    prompt = fill(
        prompts["critic"],
        DATA_TYPE=sample["data_type"],
        QUESTION=question,
        SOLUTION=solution,
        ANSWER=sample["answer"],
    )
    raw = chat(
        client,
        prompt=prompt,
        name=f"critic_{sample['id']}",
        model=config.model,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
        reasoning=config.reasoning,
        print_llm_io=print_llm_io,
    )
    decision = parse_pass_fail(raw)
    return {"id": sample["id"], "decision": decision, "raw": raw}


def hitl_one(client, config, prompts, sample, print_llm_io) -> dict:
    prompt = fill(
        prompts["hitl"],
        DATA_TYPE=sample["data_type"],
        QUESTION=sample["question"],
        OPTIONS=json.dumps(sample.get("options") or {}, ensure_ascii=False),
        ANSWER=sample["answer"],
        COT=sample.get("cot") or "",
        SES=json.dumps(sample.get("ses") or {}, ensure_ascii=False),
    )
    data, raw = chat_json(client, config, prompt, f"hitl_{sample['id']}", print_llm_io)
    decision = "FAIL"
    reason = raw
    if isinstance(data, dict):
        decision = str(data.get("decision") or "FAIL").upper()
        reason = str(data.get("reason") or "")
    if decision not in {"PASS", "FAIL"}:
        decision = parse_pass_fail(raw)
    return {"id": sample["id"], "decision": decision, "reason": reason}


def verify_batch(client, config, prompts, samples, print_llm_io):
    ses_rows = []
    critic_rows = []
    verified = []
    for sample in samples:
        ses = verify(sample)
        ses_rows.append(ses)
        critic = critic_one(client, config, prompts, sample, print_llm_io)
        critic_rows.append(critic)
        item = dict(sample)
        item["ses"] = ses
        item["critic"] = critic["decision"]
        if ses["pass"] and critic["decision"] == "PASS":
            verified.append(item)
            logger.info("verified keep %s %s", sample["id"], ses["status"])
        else:
            logger.info("verified drop %s ses=%s critic=%s", sample["id"], ses["status"], critic["decision"])
    return ses_rows, critic_rows, verified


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
    prompts = {
        name: load_text_prompt(config.project_root, name)
        for name in ("extract_seeds", "decompose", "generate_qa", "inject_cot", "critic", "hitl")
    }

    logger.info("=== Stage 1: Load sources ===")
    sources = load_jsonl(config.sources)
    write_jsonl(run_dir / "loaded_sources.jsonl", sources)
    logger.info("sources=%d", len(sources))

    logger.info("=== Stage 2: Seed extraction + dedup ===")
    seeds_raw = []
    for src in sources:
        prompt = fill(prompts["extract_seeds"], SOURCE=src.get("source", ""), TEXT=src.get("text", ""))
        data, _ = chat_json(client, config, prompt, f"extract_{src['id']}", args.print_llm_io)
        for i, item in enumerate(as_list(data, "seeds"), start=1):
            if not isinstance(item, dict):
                continue
            theorem = str(item.get("theorem") or "").strip()
            if not theorem:
                continue
            seeds_raw.append(
                {
                    "id": f"{src['id']}-seed-{i}",
                    "source_id": src["id"],
                    "theorem": theorem,
                    "principle": str(item.get("principle") or "").strip(),
                    "keywords": item.get("keywords") or [],
                    "text": theorem + " " + str(item.get("principle") or ""),
                }
            )
    write_jsonl(run_dir / "seeds_raw.jsonl", seeds_raw)
    seeds, seed_dups = dedup_texts(seeds_raw, "text", config.dedup_cosine)
    write_jsonl(run_dir / "seeds.jsonl", seeds)
    write_json(run_dir / "seed_dups.json", seed_dups)
    logger.info("seeds_raw=%d kept=%d dropped=%d", len(seeds_raw), len(seeds), len(seed_dups))
    if not seeds:
        raise RuntimeError("no seeds extracted")

    logger.info("=== Stage 3: Topic decomposition + dedup ===")
    topics_raw = []
    for seed in seeds:
        prompt = fill(
            prompts["decompose"],
            K=config.topics_per_seed,
            THEOREM=seed["theorem"],
            PRINCIPLE=seed["principle"],
            KEYWORDS=", ".join(seed.get("keywords") or []),
        )
        data, _ = chat_json(client, config, prompt, f"topic_{seed['id']}", args.print_llm_io)
        for i, item in enumerate(as_list(data, "topics")[: config.topics_per_seed], start=1):
            if isinstance(item, str):
                topic = item.strip()
                kws = seed.get("keywords") or []
            elif isinstance(item, dict):
                topic = str(item.get("topic") or "").strip()
                kws = item.get("keywords") or seed.get("keywords") or []
            else:
                continue
            if not topic:
                continue
            topics_raw.append(
                {
                    "id": f"{seed['id']}-topic-{i}",
                    "seed_id": seed["id"],
                    "topic": topic,
                    "keywords": kws if isinstance(kws, list) else [str(kws)],
                    "text": topic,
                }
            )
    write_jsonl(run_dir / "topics_raw.jsonl", topics_raw)
    topics, topic_dups = dedup_texts(topics_raw, "text", config.dedup_cosine)
    write_jsonl(run_dir / "topics.jsonl", topics)
    write_json(run_dir / "topic_dups.json", topic_dups)
    logger.info("topics_raw=%d kept=%d", len(topics_raw), len(topics))
    if not topics:
        raise RuntimeError("no topics generated")

    logger.info("=== Stage 4: Task-adaptive QA generation ===")
    qa_raw = []
    for i, data_type in enumerate(TASK_TYPES):
        topic_row = topics[i % len(topics)]
        qid = f"q-{i+1:02d}"
        item = generate_one(client, config, prompts, topic_row, data_type, qid, args.print_llm_io)
        if item:
            qa_raw.append(item)
            logger.info("generated %s %s", qid, data_type)
        else:
            logger.warning("generation failed %s %s", qid, data_type)
    write_jsonl(run_dir / "qa_raw.jsonl", qa_raw)
    logger.info("qa_raw=%d", len(qa_raw))

    logger.info("=== Stage 5: Adaptive CoT injection ===")
    qa_cot = [inject_cot(client, config, prompts, sample, args.print_llm_io) for sample in qa_raw]
    write_jsonl(run_dir / "qa_cot.jsonl", qa_cot)
    logger.info("cot_injected=%d with_trace=%d", len(qa_cot), sum(1 for s in qa_cot if s.get("cot")))

    logger.info("=== Stage 6: Hybrid verification (SES + critic) ===")
    ses_rows, critic_rows, verified = verify_batch(client, config, prompts, qa_cot, args.print_llm_io)
    write_jsonl(run_dir / "ses_signals.jsonl", ses_rows)
    write_jsonl(run_dir / "critic.jsonl", critic_rows)
    write_jsonl(run_dir / "verified.jsonl", verified)
    logger.info("verified=%d / %d", len(verified), len(qa_cot))

    logger.info("=== Stage 7: PII + semantic dedup ===")
    pii_dropped = []
    pii_kept = []
    for sample in verified:
        blob = " ".join(
            [
                sample.get("question") or "",
                sample.get("answer") or "",
                sample.get("cot") or "",
            ]
        )
        if has_pii(blob):
            pii_dropped.append({"id": sample["id"]})
            logger.info("pii drop %s", sample["id"])
        else:
            pii_kept.append(sample)
    write_jsonl(run_dir / "pii_dropped.jsonl", pii_dropped)
    deduped, qa_dups = dedup_texts(pii_kept, "question", config.dedup_cosine)
    write_jsonl(run_dir / "deduped.jsonl", deduped)
    write_json(run_dir / "qa_dups.json", qa_dups)
    logger.info("after pii=%d deduped=%d", len(pii_kept), len(deduped))

    logger.info("=== Stage 8: HITL stand-in + optional regenerate ===")
    hitl_rows = [hitl_one(client, config, prompts, sample, args.print_llm_io) for sample in deduped]
    write_jsonl(run_dir / "hitl.jsonl", hitl_rows)
    fail_ids = {row["id"] for row in hitl_rows if row["decision"] != "PASS"}
    error_rate = (len(fail_ids) / len(hitl_rows)) if hitl_rows else 1.0
    logger.info("hitl_fail=%d rate=%.3f tau=%.3f", len(fail_ids), error_rate, config.hitl_tau)
    final = [s for s in deduped if s["id"] not in fail_ids]
    regenerated = []
    if error_rate > config.hitl_tau and fail_ids:
        logger.info("HITL tau exceeded; regenerating failed items once")
        topic_by_name = {t["topic"]: t for t in topics}
        for sample in deduped:
            if sample["id"] not in fail_ids:
                continue
            topic_row = topic_by_name.get(sample["topic"]) or topics[0]
            new_id = sample["id"] + "-r"
            item = generate_one(
                client, config, prompts, topic_row, sample["data_type"], new_id, args.print_llm_io
            )
            if not item:
                continue
            item = inject_cot(client, config, prompts, item, args.print_llm_io)
            ses = verify(item)
            critic = critic_one(client, config, prompts, item, args.print_llm_io)
            item["ses"] = ses
            item["critic"] = critic["decision"]
            if not (ses["pass"] and critic["decision"] == "PASS"):
                continue
            if has_pii(item["question"] + item["answer"]):
                continue
            audit = hitl_one(client, config, prompts, item, args.print_llm_io)
            hitl_rows.append(audit)
            if audit["decision"] == "PASS":
                regenerated.append(item)
        write_jsonl(run_dir / "hitl.jsonl", hitl_rows)
        final.extend(regenerated)
    write_jsonl(run_dir / "final.jsonl", final)
    logger.info("final=%d regenerated=%d", len(final), len(regenerated))

    summary = {
        "counts": {
            "sources": len(sources),
            "seeds": len(seeds),
            "topics": len(topics),
            "qa_raw": len(qa_raw),
            "verified": len(verified),
            "deduped": len(deduped),
            "final": len(final),
        },
        "hyperparameters": {
            "model": config.model,
            "dedup_cosine": config.dedup_cosine,
            "hitl_tau": config.hitl_tau,
        },
        "hitl_error_rate": error_rate,
        "artifacts": [
            "loaded_sources.jsonl",
            "seeds.jsonl",
            "topics.jsonl",
            "qa_raw.jsonl",
            "qa_cot.jsonl",
            "ses_signals.jsonl",
            "critic.jsonl",
            "verified.jsonl",
            "deduped.jsonl",
            "hitl.jsonl",
            "final.jsonl",
        ],
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("wrote %s", run_dir)
    if not final:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
