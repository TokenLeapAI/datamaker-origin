#!/usr/bin/env python3
"""Genie content-grounded dataset generation (quick run)."""
from __future__ import annotations
import argparse, logging, os, re, sys
from datetime import datetime, timezone
from pathlib import Path
_PROJECT=Path(__file__).resolve().parent
sys.path.insert(0,str(_PROJECT))
from lib.config import Config, bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, fill, load_jsonl, load_text_prompt, write_json, write_jsonl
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

def parse_qa(raw):
    qm=re.search(r"(?i)question\s*:\s*(.+)", raw or "")
    am=re.search(r"(?i)answer\s*:\s*(.+)", raw or "", re.S)
    if not qm or not am: return None, None
    return qm.group(1).strip(), am.group(1).strip().split("\n")[0].strip()

def parse_score(raw):
    m=re.search(r"(?i)score\s*[:=]\s*(\d+(?:\.\d+)?)", raw or "")
    return float(m.group(1)) if m else None

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--print-llm-io",action="store_true")
    args=ap.parse_args(); config=load_config(Path(args.config))
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir=config.output_dir/f"run-{stamp}"; config=bind_run_output_dir(config,run_dir); setup_logging(config)
    client=make_client(); docs=load_jsonl(config.documents); write_jsonl(run_dir/"loaded.jsonl", docs)
    # Stage 1: prepare — drop too-short passages
    prepared=[d for d in docs if len(d.get("text","").split())>=8]
    write_jsonl(run_dir/"prepared.jsonl", prepared)
    logger.info("prepared=%d/%d", len(prepared), len(docs))
    p_g=load_text_prompt(config.project_root,"generate_qa")
    p_f=load_text_prompt(config.project_root,"faithfulness")
    p_q=load_text_prompt(config.project_root,"quality")
    kept=[]
    for d in prepared:
        raw=chat(client,prompt=fill(p_g,text=d["text"]),name=f"gen_{d['id']}",model=config.model,temperature=config.temperature,max_tokens=config.max_tokens,reasoning=config.reasoning,print_llm_io=args.print_llm_io)
        q,a=parse_qa(raw)
        if not q or not a:
            append_jsonl(run_dir/"filtered.jsonl", {"id":d["id"],"reason":"parse"}); continue
        n_ans=len(a.split()); n_doc=max(1,len(d["text"].split()))
        if n_ans < config.min_answer_words or n_ans > config.max_answer_ratio * n_doc:
            append_jsonl(run_dir/"filtered.jsonl", {"id":d["id"],"question":q,"answer":a,"reason":"length"}); logger.info("FILTER length %s", d["id"]); continue
        faith=chat(client,prompt=fill(p_f,text=d["text"],question=q,answer=a),name=f"faith_{d['id']}",model=config.model,temperature=0.0,max_tokens=8,reasoning=config.reasoning,print_llm_io=args.print_llm_io)
        if not faith.strip().lower().startswith("y"):
            append_jsonl(run_dir/"filtered.jsonl", {"id":d["id"],"question":q,"answer":a,"reason":"faithfulness"}); logger.info("FILTER faith %s", d["id"]); continue
        qs=chat(client,prompt=fill(p_q,question=q,answer=a),name=f"qual_{d['id']}",model=config.model,temperature=0.0,max_tokens=8,reasoning=config.reasoning,print_llm_io=args.print_llm_io)
        score=parse_score(qs) or 0.0
        if score < config.quality_threshold:
            append_jsonl(run_dir/"filtered.jsonl", {"id":d["id"],"question":q,"answer":a,"quality":score,"reason":"quality"}); logger.info("FILTER quality %s", d["id"]); continue
        row={"id":d["id"],"document":d["text"],"question":q,"answer":a,"quality":score}
        kept.append(row); append_jsonl(run_dir/"kept.jsonl", row); logger.info("KEEP %s q=%s", d["id"], q[:60])
    write_json(run_dir/"run_summary.json", {"docs":len(docs),"prepared":len(prepared),"kept":len(kept)})
    logger.info("done kept=%d run_dir=%s", len(kept), run_dir)
    if not kept: raise SystemExit(1)
if __name__=="__main__": main()
