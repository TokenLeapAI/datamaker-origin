#!/usr/bin/env python3
"""OpenMathInstruct-2 style math instruction synthesis (quick run)."""
from __future__ import annotations
import argparse, logging, os, re, sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
_PROJECT=Path(__file__).resolve().parent
sys.path.insert(0,str(_PROJECT))
from lib.config import Config, bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, fill, load_jsonl, load_text_prompt, write_json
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

def parse_final(raw):
    m=re.search(r"(?i)final answer\s*:\s*(.+)", raw or "")
    if m: return m.group(1).strip().split()[0].strip(".")
    nums=re.findall(r"-?\d+(?:\.\d+)?", raw or "")
    return nums[-1] if nums else None
def overlap(a,b):
    ta=set(re.findall(r"[a-z0-9]+", a.lower())); tb=set(re.findall(r"[a-z0-9]+", b.lower()))
    if not ta or not tb: return 0.0
    return len(ta&tb)/max(1,len(ta|tb))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--print-llm-io",action="store_true")
    args=ap.parse_args(); config=load_config(Path(args.config))
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir=config.output_dir/f"run-{stamp}"; config=bind_run_output_dir(config,run_dir); setup_logging(config)
    client=make_client(); seeds=load_jsonl(config.seeds); tests=load_jsonl(config.test_bank)
    p_q=load_text_prompt(config.project_root,"aug_question"); p_s=load_text_prompt(config.project_root,"solve")
    kept=[]
    # solution aug for seeds
    for s in seeds:
        sol=chat(client,prompt=fill(p_s,question=s["question"]),name=f"sol_{s['id']}",model=config.model,temperature=0.2,max_tokens=config.max_tokens,reasoning=config.reasoning,print_llm_io=args.print_llm_io)
        row={"id":f"{s['id']}_sol","question":s["question"],"solution":sol,"answer":s.get("answer"),"source":"solution_aug"}
        kept.append(row); append_jsonl(run_dir/"kept.jsonl", row); logger.info("KEEP sol %s", s["id"])
    # question aug
    for s in seeds:
        nq=chat(client,prompt=fill(p_q,question=s["question"]),name=f"q_{s['id']}",model=config.model,temperature=config.temperature,max_tokens=128,reasoning=config.reasoning,print_llm_io=args.print_llm_io).strip()
        if any(overlap(nq,t["question"])>0.9 for t in tests):
            append_jsonl(run_dir/"filtered.jsonl", {"question":nq,"reason":"decontam"}); logger.info("FILTER decontam"); continue
        answers=[]
        sols=[]
        for i in range(config.n_solutions):
            sol=chat(client,prompt=fill(p_s,question=nq),name=f"ns_{s['id']}_{i}",model=config.model,temperature=0.8,max_tokens=config.max_tokens,reasoning=config.reasoning,print_llm_io=args.print_llm_io)
            sols.append(sol); answers.append(parse_final(sol))
        maj=Counter([a for a in answers if a]).most_common(1)
        if not maj: 
            append_jsonl(run_dir/"filtered.jsonl", {"question":nq,"reason":"no_answer"}); continue
        ans=maj[0][0]
        # pick a solution matching majority
        sol_pick=next((sol for sol,a in zip(sols,answers) if a==ans), sols[0])
        row={"id":f"{s['id']}_new","question":nq,"solution":sol_pick,"answer":ans,"source":"question_aug"}
        kept.append(row); append_jsonl(run_dir/"kept.jsonl", row); logger.info("KEEP new %s ans=%s", s["id"], ans)
    write_json(run_dir/"run_summary.json", {"seeds":len(seeds),"kept":len(kept)})
    logger.info("done kept=%d run_dir=%s", len(kept), run_dir)
    if not kept: raise SystemExit(1)
if __name__=="__main__": main()
