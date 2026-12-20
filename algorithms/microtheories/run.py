#!/usr/bin/env python3
"""Microtheory fact distillation (quick run)."""
from __future__ import annotations
import argparse, logging, os, sys
from datetime import datetime, timezone
from pathlib import Path
_PROJECT=Path(__file__).resolve().parent
sys.path.insert(0,str(_PROJECT))
from lib.config import Config, bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, fill, load_jsonl, load_text_prompt, write_json
from lib.textsim import bow_cos
from openai import OpenAI
logger=logging.getLogger(__name__); _ATTEMPTS=2
def setup_logging(config):
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root=logging.getLogger(); root.handlers.clear(); root.setLevel(logging.DEBUG)
    c=logging.StreamHandler(); c.setLevel(logging.INFO)
    c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s","%H:%M:%S")); root.addHandler(c)
    f=logging.FileHandler(config.run_log,"w",encoding="utf-8"); f.setLevel(logging.DEBUG)
    f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s","%H:%M:%S")); root.addHandler(f)
DEFAULT_OPENAI_BASE_URL="https://openrouter.ai/api/v1"
def _resolve_api_key():
    v=os.environ.get("OPENAI_API_KEY","").strip()
    if not v: raise RuntimeError("Set OPENAI_API_KEY")
    return v
def make_client():
    return OpenAI(api_key=_resolve_api_key(), base_url=os.environ.get("OPENAI_BASE_URL","").strip() or DEFAULT_OPENAI_BASE_URL)
def log_io(kind,name,text,enabled):
    if enabled: logger.info("=== %s %s BEGIN ===\n%s\n=== %s %s END ===", name.upper(), kind, text, name.upper(), kind)

def chat(client,*,prompt,name,model,temperature,max_tokens,reasoning,print_llm_io):
    last=None
    for attempt in range(1,_ATTEMPTS+1):
        log_io("PROMPT",name,prompt,print_llm_io)
        try:
            resp=client.chat.completions.create(model=model,messages=[{"role":"user","content":prompt}],temperature=temperature,max_tokens=max_tokens)
            raw=(resp.choices[0].message.content or "") if resp.choices else ""
        except Exception as exc:
            last=exc; logger.warning("%s fail %d: %s",name,attempt,exc); continue
        if not isinstance(raw,str): raw=str(raw)
        log_io("RESPONSE",name,raw,print_llm_io); return raw
    raise RuntimeError(f"{name}: {last}")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--print-llm-io",action="store_true")
    args=ap.parse_args(); config=load_config(Path(args.config))
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir=config.output_dir/f"run-{stamp}"; config=bind_run_output_dir(config,run_dir); setup_logging(config)
    client=make_client(); qas=load_jsonl(config.documents)
    p_f=load_text_prompt(config.project_root,"facts"); p_g=load_text_prompt(config.project_root,"generic"); p_e=load_text_prompt(config.project_root,"entails")
    raw_facts=[]
    logger.info("=== Extract facts ===")
    for q in qas:
        raw=chat(client,prompt=fill(p_f,question=q["question"],answer=q["answer"]),name=f"fact_{q['id']}",
                 model=config.model,temperature=config.temperature,max_tokens=config.max_tokens,reasoning=config.reasoning,print_llm_io=args.print_llm_io)
        for line in raw.splitlines():
            fact=line.strip().lstrip("0123456789.-) ").strip()
            if fact: raw_facts.append({"qid":q["id"],"fact":fact})
    for r in raw_facts: append_jsonl(run_dir/"facts_raw.jsonl", r)
    logger.info("=== Generic filter + soft dedup ===")
    generic=[]
    for r in raw_facts:
        ans=chat(client,prompt=fill(p_g,fact=r["fact"]),name="generic",model=config.model,temperature=0.0,max_tokens=4,reasoning=config.reasoning,print_llm_io=args.print_llm_io)
        if ans.strip().lower().startswith("y"):
            if any(bow_cos(r["fact"], g["fact"])>=config.dedup_threshold for g in generic):
                append_jsonl(run_dir/"filtered.jsonl", {**r,"reason":"dedup"}); continue
            generic.append(r); append_jsonl(run_dir/"facts_generic.jsonl", r)
    logger.info("=== Entailment condensation ===")
    condensed=list(generic)
    removed=set()
    for i,a in enumerate(generic):
        if i in removed: continue
        for j,b in enumerate(generic):
            if i==j or j in removed: continue
            ans=chat(client,prompt=fill(p_e,a=a["fact"],b=b["fact"]),name="ent",model=config.model,temperature=0.0,max_tokens=4,reasoning=config.reasoning,print_llm_io=args.print_llm_io)
            if ans.strip().lower().startswith("y"):
                removed.add(j); append_jsonl(run_dir/"filtered.jsonl", {**b,"reason":"entailed"})
    condensed=[g for i,g in enumerate(generic) if i not in removed]
    # usage proxy: prefer facts covering more qids / longer
    scored=sorted(condensed, key=lambda r: (len(r["fact"]), r["qid"]), reverse=True)[:config.top_n]
    for r in scored: append_jsonl(run_dir/"kept.jsonl", r); logger.info("KEEP %s", r["fact"][:80])
    write_json(run_dir/"run_summary.json", {"qas":len(qas),"raw":len(raw_facts),"generic":len(generic),"condensed":len(condensed),"kept":len(scored)})
    logger.info("done kept=%d run_dir=%s", len(scored), run_dir)
    if not scored: raise SystemExit(1)
if __name__=="__main__": main()
