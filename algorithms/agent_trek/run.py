#!/usr/bin/env python3
"""AgentTrek tutorial→trajectory synthesis (quick run; BrowserGym stand-in)."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT))

from lib.config import Config, bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.parse import extract_json, parse_success, parse_yes_no
from lib.rules import rule_keep
from openai import OpenAI

logger = logging.getLogger(__name__)
_ATTEMPTS = 2


def setup_logging(config: Config) -> None:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)
    c = logging.StreamHandler()
    c.setLevel(logging.INFO)
    c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(c)
    f = logging.FileHandler(config.run_log, "w", encoding="utf-8")
    f.setLevel(logging.DEBUG)
    f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(f)


DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"

def _resolve_api_key() -> str:
    v = os.environ.get("OPENAI_API_KEY", "").strip()
    if not v:
        raise RuntimeError("Set OPENAI_API_KEY before running.")
    return v

def make_client() -> OpenAI:
    return OpenAI(api_key=_resolve_api_key(), base_url=os.environ.get("OPENAI_BASE_URL", "").strip() or DEFAULT_OPENAI_BASE_URL)


def log_io(kind: str, name: str, text: str, enabled: bool) -> None:
    if enabled:
        logger.info("=== %s %s BEGIN ===\n%s\n=== %s %s END ===", name.upper(), kind, text, name.upper(), kind)


def chat(
    client: OpenAI,
    *,
    prompt: str,
    name: str,
    model: str,
    temperature: float,
    max_tokens: int,
    reasoning: str,
    print_llm_io: bool,
) -> str:
    last: Exception | None = None
    for attempt in range(1, _ATTEMPTS + 1):
        log_io("PROMPT", name, prompt, print_llm_io)
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            raw = (resp.choices[0].message.content or "") if resp.choices else ""
        except Exception as exc:  # noqa: BLE001
            last = exc
            logger.warning("%s fail %d: %s", name, attempt, exc)
            continue
        if not isinstance(raw, str):
            raw = str(raw)
        log_io("RESPONSE", name, raw, print_llm_io)
        return raw
    raise RuntimeError(f"{name}: {last}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--print-llm-io", action="store_true")
    args = ap.parse_args()

    config = load_config(Path(args.config))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    config = bind_run_output_dir(config, run_dir)
    setup_logging(config)
    client = make_client()

    p_label = load_text_prompt(config.project_root, "label_tutorial")
    p_std = load_text_prompt(config.project_root, "standardize")
    p_replay = load_text_prompt(config.project_root, "replay")
    p_eval = load_text_prompt(config.project_root, "evaluate")

    logger.info("=== Stage 1: Load + rule pre-filter ===")
    docs = load_jsonl(config.documents)
    write_jsonl(run_dir / "loaded.jsonl", docs)
    rule_kept, rule_dropped = [], []
    for d in docs:
        ok, reason = rule_keep(
            d.get("text", ""),
            min_words=config.min_words,
            max_words=config.max_words,
            min_keyword_hits=config.min_keyword_hits,
        )
        row = {**d, "rule_reason": reason}
        if ok:
            rule_kept.append(row)
            append_jsonl(run_dir / "rule_kept.jsonl", row)
            logger.info("RULE KEEP %s %s", d["id"], reason)
        else:
            rule_dropped.append(row)
            append_jsonl(run_dir / "rule_dropped.jsonl", row)
            logger.info("RULE DROP %s %s", d["id"], reason)

    logger.info("=== Stage 2: LLM tutorial label ===")
    labeled = []
    for d in rule_kept:
        raw = chat(
            client,
            prompt=fill(p_label, text=d["text"]),
            name=f"label_{d['id']}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=8,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        yn = parse_yes_no(raw)
        row = {**d, "is_tutorial": yn, "label_raw": raw[:200]}
        labeled.append(row)
        append_jsonl(run_dir / "labeled.jsonl", row)
        logger.info("LABEL %s is_tutorial=%s", d["id"], yn)

    tutorials = [r for r in labeled if r.get("is_tutorial") is True]
    logger.info("tutorials=%d / labeled=%d", len(tutorials), len(labeled))

    logger.info("=== Stage 3: Standardize ===")
    standardized = []
    for d in tutorials:
        raw = chat(
            client,
            prompt=fill(p_std, text=d["text"]),
            name=f"std_{d['id']}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        obj = extract_json(raw)
        if not isinstance(obj, dict) or "steps" not in obj:
            logger.warning("STD FAIL %s", d["id"])
            continue
        row = {
            "id": d["id"],
            "platform": obj.get("platform", "web"),
            "task": obj.get("task", ""),
            "prerequisites": obj.get("prerequisites", []),
            "steps": obj.get("steps", []),
            "outcome": obj.get("outcome", ""),
            "source_text": d["text"],
        }
        standardized.append(row)
        append_jsonl(run_dir / "standardized.jsonl", row)
        logger.info("STD %s task=%r steps=%d", d["id"], row["task"][:60], len(row["steps"]))

    logger.info("=== Stage 4: Guided replay (LLM stand-in) ===")
    trajectories = []
    for s in standardized:
        raw = chat(
            client,
            prompt=fill(
                p_replay,
                platform=s["platform"],
                task=s["task"],
                prerequisites=json.dumps(s["prerequisites"], ensure_ascii=False),
                steps=json.dumps(s["steps"], ensure_ascii=False),
                outcome=s["outcome"],
            ),
            name=f"replay_{s['id']}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        obj = extract_json(raw)
        if not isinstance(obj, dict) or "steps" not in obj:
            logger.warning("REPLAY FAIL %s", s["id"])
            continue
        row = {**s, "trajectory_steps": obj.get("steps", []), "completed_flag": obj.get("completed", True)}
        trajectories.append(row)
        append_jsonl(run_dir / "trajectories_raw.jsonl", row)
        logger.info("REPLAY %s n_steps=%d", s["id"], len(row["trajectory_steps"]))

    logger.info("=== Stage 5: Evaluate + filter ===")
    kept, filtered = [], []
    for t in trajectories:
        raw = chat(
            client,
            prompt=fill(
                p_eval,
                task=t["task"],
                steps=json.dumps(t["steps"], ensure_ascii=False),
                outcome=t["outcome"],
                trajectory=json.dumps(t["trajectory_steps"], ensure_ascii=False)[:3000],
            ),
            name=f"eval_{t['id']}",
            model=config.model,
            temperature=0.0,
            max_tokens=128,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        ok = parse_success(raw)
        row = {**t, "eval_success": ok, "eval_raw": raw[:400]}
        if ok is True:
            kept.append(row)
            append_jsonl(run_dir / "kept.jsonl", row)
            logger.info("KEEP %s", t["id"])
        else:
            filtered.append(row)
            append_jsonl(run_dir / "filtered.jsonl", row)
            logger.info("FILTER %s success=%s", t["id"], ok)

    summary = {
        "docs": len(docs),
        "rule_kept": len(rule_kept),
        "tutorials": len(tutorials),
        "standardized": len(standardized),
        "trajectories": len(trajectories),
        "kept": len(kept),
        "filtered": len(filtered),
        "model": config.model,
        "artifacts": {
            "loaded": "loaded.jsonl",
            "rule_kept": "rule_kept.jsonl",
            "labeled": "labeled.jsonl",
            "standardized": "standardized.jsonl",
            "trajectories_raw": "trajectories_raw.jsonl",
            "kept": "kept.jsonl",
            "filtered": "filtered.jsonl",
        },
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("done kept=%d run_dir=%s", len(kept), run_dir)
    if not kept:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
