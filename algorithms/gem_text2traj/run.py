#!/usr/bin/env python3
"""GEM: synthesize tool-use trajectories from procedural text."""
from __future__ import annotations
import argparse, json, logging, sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))
from lib.config import bind_run_output_dir, load_config
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.validate import extract_json, rule_check
from common_lib.llm import make_client

logger = logging.getLogger(__name__)

def setup_logging(config):
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root=logging.getLogger(); root.handlers.clear(); root.setLevel(logging.DEBUG)
    c=logging.StreamHandler(); c.setLevel(logging.INFO); c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s","%H:%M:%S")); root.addHandler(c)
    f=logging.FileHandler(config.run_log,"w",encoding="utf-8"); f.setLevel(logging.DEBUG); f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s","%H:%M:%S")); root.addHandler(f)

def chat(client, *, prompt, name, model, temperature, max_tokens, reasoning, print_llm_io):
    last=None
    extra_body={"reasoning":{"effort": str(reasoning)}} if reasoning else None
    for attempt in range(1,3):
        if print_llm_io: logger.info("=== %s PROMPT BEGIN ===\n%s\n=== %s PROMPT END ===", name.upper(), prompt, name.upper())
        try:
            kwargs={"model": model, "messages":[{"role":"user","content": prompt}], "temperature": temperature, "max_tokens": max_tokens}
            if extra_body: kwargs["extra_body"]=extra_body
            resp=client.chat.completions.create(**kwargs)
            raw=(resp.choices[0].message.content or "") if resp.choices else ""
        except Exception as exc:
            last=exc; logger.warning("%s fail %d: %s", name, attempt, exc); continue
        if not isinstance(raw,str): raw=str(raw)
        if print_llm_io: logger.info("=== %s RESPONSE BEGIN ===\n%s\n=== %s RESPONSE END ===", name.upper(), raw, name.upper())
        return raw
    raise RuntimeError(f"{name}: {last}")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--print-llm-io", action="store_true")
    args=ap.parse_args(); config=load_config(Path(args.config))
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"); run_dir=config.output_dir/f"run-{stamp}"
    config=bind_run_output_dir(config, run_dir); setup_logging(config); client=make_client()
    prompts={n: load_text_prompt(config.project_root, n) for n in ("filter","extract","generate","refine","judge")}

    logger.info("=== Stage 1: Load ===")
    rows=load_jsonl(config.texts); write_jsonl(run_dir/"loaded.jsonl", rows); logger.info("texts=%d", len(rows))

    logger.info("=== Stage 2: Text filtering ===")
    kept=[]
    decisions=[]
    for row in rows:
        raw=chat(client, prompt=fill(prompts["filter"], text=row["text"]), name="filter", model=config.model, temperature=0.0, max_tokens=256, reasoning=config.reasoning, print_llm_io=args.print_llm_io)
        obj=extract_json(raw) or {}
        ok=bool(obj.get("multi_step"))
        decisions.append({"id": row["id"], "multi_step": ok, "reason": obj.get("reason"), "raw": raw})
        logger.info("filter %s keep=%s", row["id"], ok)
        if ok: kept.append(row)
    write_jsonl(run_dir/"filter_decisions.jsonl", decisions); write_jsonl(run_dir/"filtered.jsonl", kept)

    extracted=[]; generated=[]; refined=[]; ruled=[]; final=[]
    for row in kept:
        logger.info("=== Stage 3: Extract %s ===", row["id"])
        raw=chat(client, prompt=fill(prompts["extract"], text=row["text"]), name="extract", model=config.model, temperature=config.temperature, max_tokens=config.max_tokens, reasoning=config.reasoning, print_llm_io=args.print_llm_io)
        ext=extract_json(raw) or {"workflows":[], "tools":[]}
        extracted.append({"id": row["id"], **ext})
        logger.info("=== Stage 4: Generate %s ===", row["id"])
        raw=chat(client, prompt=fill(prompts["generate"], text=row["text"], extract_json=json.dumps(ext, ensure_ascii=False)), name="generate", model=config.model, temperature=config.temperature, max_tokens=config.max_tokens, reasoning=config.reasoning, print_llm_io=args.print_llm_io)
        traj=extract_json(raw) or {}
        traj["id"]=row["id"]; generated.append(traj)
        logger.info("=== Stage 5: Refine %s ===", row["id"])
        raw=chat(client, prompt=fill(prompts["refine"], traj_json=json.dumps(traj, ensure_ascii=False)), name="refine", model=config.model, temperature=config.temperature, max_tokens=config.max_tokens, reasoning=config.reasoning, print_llm_io=args.print_llm_io)
        ref=extract_json(raw) or traj
        ref["id"]=row["id"]; refined.append(ref)
        logger.info("=== Stage 6: Validate %s ===", row["id"])
        ok, reason=rule_check(ref)
        ruled.append({"id": row["id"], "rule_ok": ok, "reason": reason})
        if not ok:
            logger.info("rule drop %s: %s", row["id"], reason); continue
        raw=chat(client, prompt=fill(prompts["judge"], traj_json=json.dumps(ref, ensure_ascii=False)), name="judge", model=config.model, temperature=0.0, max_tokens=256, reasoning=config.reasoning, print_llm_io=args.print_llm_io)
        judge=extract_json(raw) or {}
        if not judge.get("pass", False):
            logger.info("judge drop %s: %s", row["id"], judge.get("reason")); continue
        ref["judge"]=judge; final.append(ref)

    write_jsonl(run_dir/"extracted.jsonl", extracted)
    write_jsonl(run_dir/"generated.jsonl", generated)
    write_jsonl(run_dir/"refined.jsonl", refined)
    write_jsonl(run_dir/"rule_checked.jsonl", ruled)
    write_jsonl(run_dir/"final.jsonl", final)
    write_json(run_dir/"run_summary.json", {"loaded": len(rows), "filtered": len(kept), "final": len(final), "model": config.model})
    logger.info("final=%d run_dir=%s", len(final), run_dir)
    return 0 if final else 1

if __name__=="__main__":
    raise SystemExit(main())
