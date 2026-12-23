#!/usr/bin/env python3
"""SciLitLLM CPT/SFT data curation (quick run)."""
from __future__ import annotations
import argparse, json, logging, os, re, sys
from datetime import datetime, timezone
from pathlib import Path
_PROJECT=Path(__file__).resolve().parent
sys.path.insert(0,str(_PROJECT))
from lib.config import Config, bind_run_output_dir, load_config
from lib.dedup import similar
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

def parse_score(raw):
    m=re.search(r"(?i)score\s*[:=]\s*(\d+(?:\.\d+)?)", raw or "")
    return float(m.group(1)) if m else None
def extract_json(raw):
    m=re.search(r"```(?:json)?\s*([\s\S]*?)```", raw or "")
    text=m.group(1).strip() if m else (raw or "").strip()
    try: return json.loads(text)
    except Exception:
        m=re.search(r"\[[\s\S]*\]", text)
        if not m: return None
        try: return json.loads(m.group(0))
        except Exception: return None
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--print-llm-io",action="store_true")
    args=ap.parse_args(); config=load_config(Path(args.config))
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir=config.output_dir/f"run-{stamp}"; config=bind_run_output_dir(config,run_dir); setup_logging(config)
    client=make_client(); docs=load_jsonl(config.documents); tasks=load_jsonl(config.tasks)
    p_c=load_text_prompt(config.project_root,"cleanup"); p_q=load_text_prompt(config.project_root,"quality"); p_i=load_text_prompt(config.project_root,"instruct")
    cleaned=[]
    logger.info("=== CPT cleanup + quality ===")
    for d in docs:
        text=chat(client,prompt=fill(p_c,text=d["text"]),name=f"clean_{d['id']}",model=config.model,temperature=0.0,max_tokens=config.max_tokens,reasoning=config.reasoning,print_llm_io=args.print_llm_io).strip()
        sc_raw=chat(client,prompt=fill(p_q,text=text),name=f"qual_{d['id']}",model=config.model,temperature=0.0,max_tokens=8,reasoning=config.reasoning,print_llm_io=args.print_llm_io)
        score=parse_score(sc_raw) or 0
        row={**d,"cleaned":text,"score":score}; cleaned.append(row); append_jsonl(run_dir/"scored.jsonl", row); logger.info("score %s=%.1f", d["id"], score)
    cleaned_sorted=sorted(cleaned, key=lambda r: r["score"], reverse=True)
    k=max(1,int(len(cleaned_sorted)*config.keep_ratio))
    cpt_kept=[r for r in cleaned_sorted[:k] if r["score"]>=config.min_score] or cleaned_sorted[:k]
    for r in cpt_kept: append_jsonl(run_dir/"cpt_kept.jsonl", r)
    logger.info("=== SFT instruction synth ===")
    instr=[]; 
    for r in cpt_kept:
        task=tasks[len(instr)%len(tasks)]["task"]
        raw=chat(client,prompt=fill(p_i,n=config.instructions_per_doc,task=task,text=r["cleaned"]),name=f"ins_{r['id']}",
                 model=config.model,temperature=config.temperature,max_tokens=config.max_tokens,reasoning=config.reasoning,print_llm_io=args.print_llm_io)
        arr=extract_json(raw) or []
        if isinstance(arr, dict): arr=[arr]
        for a in arr:
            instr.append({"doc_id":r["id"],"task":task,"instruction":a.get("instruction",""),"output":a.get("output","")})
    # dedup
    kept=[]
    for a in instr:
        if any(similar(a["instruction"], b["instruction"])>=config.dedup_threshold for b in kept):
            append_jsonl(run_dir/"filtered.jsonl", {**a,"decision":"dedup"}); continue
        kept.append(a); append_jsonl(run_dir/"kept.jsonl", a); logger.info("KEEP instr %s", a["instruction"][:60])
    write_json(run_dir/"run_summary.json", {"docs":len(docs),"cpt_kept":len(cpt_kept),"instructions":len(kept)})
    logger.info("done instr=%d run_dir=%s", len(kept), run_dir)
    if not kept: raise SystemExit(1)
if __name__=="__main__": main()
