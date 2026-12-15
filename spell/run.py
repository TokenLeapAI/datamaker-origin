#!/usr/bin/env python3
"""SPELL data-synthesis loop: questioner → grounding filter → responder → verifier (no RL)."""
from __future__ import annotations
import argparse, logging, math, os, random, re, sys
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

_PROJECT = Path(__file__).resolve().parent
from openai import OpenAI

sys.path.insert(0, str(_PROJECT))
from lib.config import SpellConfig, bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, fill_prompt_template, load_jsonl, load_text_prompt, write_json
from lib.parse import parse_qa, parse_responder, parse_verifier

logger = logging.getLogger(__name__)
_ATTEMPTS = 2

def setup_logging(config: SpellConfig):
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger(); root.handlers.clear(); root.setLevel(logging.DEBUG)
    c = logging.StreamHandler(); c.setLevel(logging.INFO)
    c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")); root.addHandler(c)
    f = logging.FileHandler(config.run_log, "w", encoding="utf-8"); f.setLevel(logging.DEBUG)
    f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")); root.addHandler(f)

DEFAULT_OPENAI_BASE_URL="https://openrouter.ai/api/v1"
def _resolve_api_key():
    v=os.environ.get("OPENAI_API_KEY","").strip()
    if not v: raise RuntimeError("Set OPENAI_API_KEY before running.")
    return v
def make_client():
    return OpenAI(api_key=_resolve_api_key(), base_url=os.environ.get("OPENAI_BASE_URL","").strip() or DEFAULT_OPENAI_BASE_URL)

def log_llm_io(kind, name, text, enabled):
    if enabled:
        logger.info("=== %s %s BEGIN ===\n%s\n=== %s %s END ===", name.upper(), kind, text, name.upper(), kind)

def chat_with_retry(client, *, config, prompt, prompt_name, temperature, max_tokens, print_llm_io, parse_fn):
    last = None
    for attempt in range(1, _ATTEMPTS + 1):
        log_llm_io("PROMPT", prompt_name, prompt, print_llm_io)
        try:
            resp = client.chat.completions.create(model=config.model, messages=[{"role":"user","content":prompt}], temperature=temperature, max_tokens=max_tokens)
            raw = ""
            if resp.choices:
                message = resp.choices[0].message
                raw = (message.content if message is not None else None) or ""
            if not isinstance(raw, str): raw = str(raw)
        except Exception as exc:
            last = exc; logger.warning("%s fail %d: %s", prompt_name, attempt, exc); continue
        log_llm_io("RESPONSE", prompt_name, raw, print_llm_io)
        try:
            return parse_fn(raw)
        except Exception as exc:
            last = exc; logger.warning("%s parse fail %d: %s", prompt_name, attempt, exc)
    raise RuntimeError(f"{prompt_name} failed: {last}")

def format_docs(docs: list[dict]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        parts.append(f"[Document {i} id={d.get('id','')}]\n{d.get('text','')}")
    return "\n\n".join(parts)

def format_history(hist: list[dict]) -> str:
    if not hist:
        return "(none)"
    lines = []
    for i, h in enumerate(hist, 1):
        lines.append(f"{i}. Q: {h['question']}\n   A: {h['answer']}")
    return "\n".join(lines)

def answers_match_heuristic(a: str, b: str) -> bool:
    def norm(s: str) -> str:
        s = s.lower().strip().strip('"').strip("'")
        s = re.sub(r"^(the correct answer is|therefore, the answer is)\\s*", "", s)
        s = re.sub(r"[^a-z0-9.\\s]", " ", s)
        return re.sub(r"\\s+", " ", s).strip()
    na, nb = norm(a), norm(b)
    if not na or not nb: return False
    if na == nb: return True
    if na in nb or nb in na: return True
    return False

def gaussian_questioner_reward(success_rate: float, mu: float = 0.5, sigma: float = 0.5/3) -> float:
    # paper-shaped reward peaking near competence frontier ~0.5
    return math.exp(-0.5 * ((success_rate - mu) / sigma) ** 2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--print-llm-io", action="store_true")
    args = ap.parse_args()

    config = load_config(Path(args.config))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    config = bind_run_output_dir(config, config.output_dir / f"run-{stamp}")
    setup_logging(config)

    clusters = load_jsonl(config.clusters)[: config.max_clusters]
    prompts = {
        "questioner": load_text_prompt(config.project_root, config.prompt_questioner),
        "questioner_hist": load_text_prompt(config.project_root, config.prompt_questioner_history),
        "responder": load_text_prompt(config.project_root, config.prompt_responder),
        "grounding": load_text_prompt(config.project_root, config.prompt_grounding),
        "verifier": load_text_prompt(config.project_root, config.prompt_verifier),
    }
    client = make_client()
    rng = random.Random(0)
    history: deque = deque(maxlen=config.history_size)

    stats = {"clusters": 0, "questions": 0, "ground_filtered": 0, "kept": 0, "filtered": 0, "fail": 0}

    for cluster in clusters:
        stats["clusters"] += 1
        docs = list(cluster.get("documents") or [])
        if len(docs) < 2:
            logger.warning("skip %s: need >=2 docs", cluster.get("id")); continue
        q_docs = docs[: config.n_question_docs] if len(docs) >= config.n_question_docs else docs
        # remaining docs act as distractors for responder
        full_docs = docs
        ctx_q = format_docs(q_docs)
        ctx_full = format_docs(full_docs)

        try:
            if history:
                qa = chat_with_retry(
                    client,
                    config=config,
                    prompt=fill_prompt_template(prompts["questioner_hist"], context=ctx_q, history=format_history(list(history))),
                    prompt_name="questioner_hist", temperature=config.temperature,
                    max_tokens=config.max_tokens, print_llm_io=args.print_llm_io, parse_fn=parse_qa,
                )
            else:
                qa = chat_with_retry(
                    client,
                    config=config,
                    prompt=fill_prompt_template(prompts["questioner"], context=ctx_q),
                    prompt_name="questioner", temperature=config.temperature,
                    max_tokens=config.max_tokens, print_llm_io=args.print_llm_io, parse_fn=parse_qa,
                )
        except Exception as exc:
            stats["fail"] += 1; logger.warning("questioner fail %s: %s", cluster.get("id"), exc); continue

        stats["questions"] += 1
        append_jsonl(config.questions_output, {"cluster_id": cluster["id"], **qa, "question_docs": [d["id"] for d in q_docs]})
        logger.info("QUESTION %s: %s | ANS=%s", cluster["id"], qa["question"][:120], qa["answer"])

        # Grounding filter: answer WITHOUT documents; if matches reference → discard (not grounded)
        try:
            grounded_ans = chat_with_retry(
                    client,
                    config=config,
                    prompt=fill_prompt_template(prompts["grounding"], question=qa["question"]),
                prompt_name="grounding", temperature=0.0,
                max_tokens=256, print_llm_io=args.print_llm_io, parse_fn=parse_responder,
            )
        except Exception as exc:
            grounded_ans = ""; logger.warning("grounding fail: %s", exc)

        ungrounded = answers_match_heuristic(grounded_ans, qa["answer"])
        append_jsonl(config.grounding_output, {
            "cluster_id": cluster["id"], "question": qa["question"], "ref_answer": qa["answer"],
            "no_doc_answer": grounded_ans, "ungrounded": ungrounded,
        })
        if ungrounded:
            stats["ground_filtered"] += 1; stats["filtered"] += 1
            append_jsonl(config.filtered_output, {"cluster_id": cluster["id"], **qa, "reason": "ungrounded"})
            logger.info("FILTER ungrounded %s", cluster["id"])
            continue

        # Responder group
        responses = []
        for g in range(config.group_size):
            try:
                ans = chat_with_retry(
                    client,
                    config=config,
                    prompt=fill_prompt_template(prompts["responder"], content=ctx_full, question=qa["question"]),
                    prompt_name=f"responder_{g}", temperature=config.temperature,
                    max_tokens=config.max_tokens, print_llm_io=args.print_llm_io, parse_fn=parse_responder,
                )
            except Exception as exc:
                ans = ""; logger.warning("responder %d fail: %s", g, exc); stats["fail"] += 1
            responses.append(ans)
            append_jsonl(config.responses_output, {"cluster_id": cluster["id"], "g": g, "answer": ans, "question": qa["question"]})

        # Verifier majority per response
        correct_flags = []
        for g, ans in enumerate(responses):
            votes = []
            for v in range(config.verifier_votes):
                try:
                    decision = chat_with_retry(
                    client,
                    config=config,
                    prompt=fill_prompt_template(prompts["verifier"], problem=qa["question"], answer_1=qa["answer"], answer_2=ans),
                        prompt_name=f"verifier_{g}_{v}", temperature=0.0,
                        max_tokens=256, print_llm_io=args.print_llm_io, parse_fn=parse_verifier,
                    )
                    votes.append(bool(decision["equivalent"]))
                except Exception as exc:
                    logger.warning("verifier fail: %s", exc); votes.append(False)
            maj = sum(votes) >= (len(votes) / 2.0)
            correct_flags.append(maj)
            append_jsonl(config.verifications_output, {
                "cluster_id": cluster["id"], "g": g, "response": ans, "votes": votes, "majority_correct": maj,
            })

        success_rate = sum(correct_flags) / max(len(correct_flags), 1)
        q_reward = gaussian_questioner_reward(success_rate)
        row = {
            "cluster_id": cluster["id"], "question": qa["question"], "answer": qa["answer"],
            "responses": responses, "correct_flags": correct_flags, "success_rate": success_rate,
            "questioner_gaussian_reward": q_reward,
            "question_docs": [d["id"] for d in q_docs], "all_docs": [d["id"] for d in full_docs],
        }
        # keep if at least one correct OR success in (0,1) frontier — prefer any verified correct
        if any(correct_flags):
            append_jsonl(config.kept_output, row); stats["kept"] += 1
            history.append({"question": qa["question"], "answer": qa["answer"]})
            logger.info("KEEP %s success=%.2f reward=%.3f", cluster["id"], success_rate, q_reward)
        else:
            append_jsonl(config.filtered_output, {**row, "reason": "all_incorrect"}); stats["filtered"] += 1
            logger.info("FILTER incorrect %s success=%.2f", cluster["id"], success_rate)

    summary = {**stats, "history_final": list(history)}
    write_json(config.run_dir / "run_summary.json", summary)
    logger.info("done %s", summary)
    if stats["kept"] == 0:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
