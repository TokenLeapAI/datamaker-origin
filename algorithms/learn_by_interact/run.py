#!/usr/bin/env python3
"""Learn-by-interact agent data synthesis (quick run; env stand-in)."""
from __future__ import annotations
import argparse, json, logging, os, re, sys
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

def extract_json(raw):
    m=re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    text=m.group(1).strip() if m else raw.strip()
    try: return json.loads(text)
    except Exception:
        m=re.search(r"\{[\s\S]*\}", text)
        if not m: return None
        try: return json.loads(m.group(0))
        except Exception: return None

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--print-llm-io",action="store_true")
    args=ap.parse_args(); config=load_config(Path(args.config))
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir=config.output_dir/f"run-{stamp}"; config=bind_run_output_dir(config,run_dir); setup_logging(config)
    client=make_client(); docs=load_jsonl(config.documents); write_jsonl(run_dir/"loaded.jsonl", docs)
    p_i=load_text_prompt(config.project_root,"instruct"); p_t=load_text_prompt(config.project_root,"trajectory")
    p_b=load_text_prompt(config.project_root,"backward"); p_c=load_text_prompt(config.project_root,"committee")
    kept=[]; pair_id=0
    for d in docs:
        logger.info("=== Doc %s instruct ===", d["id"])
        raw=chat(client,prompt=fill(p_i,n=config.instructions_per_doc,text=d["text"]),name=f"inst_{d['id']}",
                 model=config.model,temperature=config.temperature,max_tokens=128,reasoning=config.reasoning,print_llm_io=args.print_llm_io)
        tasks=[ln.strip().lstrip("0123456789.-) ").strip() for ln in raw.splitlines() if ln.strip()][:config.instructions_per_doc]
        for task in tasks:
            traw=chat(client,prompt=fill(p_t,text=d["text"],task=task),name=f"traj_{d['id']}_{pair_id}",
                      model=config.model,temperature=config.temperature,max_tokens=config.max_tokens,reasoning=config.reasoning,print_llm_io=args.print_llm_io)
            obj=extract_json(traw) or {"steps":[]}
            steps=obj.get("steps") or []
            # dedupe consecutive identical actions
            dedup=[]; prev=None
            for s in steps:
                key=(s.get("action"), s.get("observation"))
                if key==prev: continue
                dedup.append(s); prev=key
            # backward on full + last 2 steps subtraj
            subs=[dedup]
            if len(dedup)>=2: subs.append(dedup[-2:])
            for sub in subs:
                if not sub: continue
                new_task=chat(client,prompt=fill(p_b,traj=json.dumps(sub,ensure_ascii=False)),name=f"back_{pair_id}",
                              model=config.model,temperature=0.2,max_tokens=64,reasoning=config.reasoning,print_llm_io=args.print_llm_io).strip()
                verdict=chat(client,prompt=fill(p_c,task=new_task,traj=json.dumps(sub,ensure_ascii=False)),name=f"com_{pair_id}",
                             model=config.model,temperature=0.0,max_tokens=8,reasoning=config.reasoning,print_llm_io=args.print_llm_io)
                ok=verdict.strip().lower().startswith("y")
                row={"id":f"p{pair_id}","doc_id":d["id"],"seed_task":task,"instruction":new_task,"trajectory":sub,"committee_ok":ok}
                append_jsonl(run_dir/"pairs_raw.jsonl", row); pair_id+=1
                if ok:
                    kept.append(row); append_jsonl(run_dir/"kept.jsonl", row); logger.info("KEEP %s", row["id"])
                else:
                    append_jsonl(run_dir/"filtered.jsonl", row); logger.info("FILTER %s", row["id"])
    write_json(run_dir/"run_summary.json", {"docs":len(docs),"kept":len(kept),"model":config.model})
    logger.info("done kept=%d run_dir=%s", len(kept), run_dir)
    if not kept: raise SystemExit(1)
if __name__=="__main__": main()
