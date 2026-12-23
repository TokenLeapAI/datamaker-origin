#!/usr/bin/env python3
"""Instruction backtranslation self-augmentation + curation (quick run)."""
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

def parse_score(raw):
    m=re.search(r"(?i)score\s*[:=]\s*(\d+(?:\.\d+)?)", raw or "")
    return float(m.group(1)) if m else None
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--print-llm-io",action="store_true")
    args=ap.parse_args(); config=load_config(Path(args.config))
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir=config.output_dir/f"run-{stamp}"; config=bind_run_output_dir(config,run_dir); setup_logging(config)
    client=make_client(); seeds=load_jsonl(config.seeds); corpus=load_jsonl(config.corpus)
    write_jsonl(run_dir/"seeds.jsonl", seeds)
    # preprocess corpus
    segs=[]
    for d in corpus:
        n=len(d.get("text","").split())
        if n < config.min_words:
            append_jsonl(run_dir/"filtered.jsonl", {**d,"reason":"short"}); continue
        segs.append(d)
    logger.info("segments=%d", len(segs))
    p_b=load_text_prompt(config.project_root,"backtranslate"); p_s=load_text_prompt(config.project_root,"score")
    kept=[{"id":s["id"],"instruction":s["instruction"],"output":s["output"],"score":5,"source":"seed"} for s in seeds]
    for k in kept: append_jsonl(run_dir/"kept.jsonl", k)
    for d in segs:
        inst=chat(client,prompt=fill(p_b,text=d["text"]),name=f"bt_{d['id']}",model=config.model,temperature=config.temperature,max_tokens=64,reasoning=config.reasoning,print_llm_io=args.print_llm_io).strip()
        sc_raw=chat(client,prompt=fill(p_s,instruction=inst,text=d["text"]),name=f"sc_{d['id']}",model=config.model,temperature=0.0,max_tokens=8,reasoning=config.reasoning,print_llm_io=args.print_llm_io)
        score=parse_score(sc_raw) or 0
        row={"id":d["id"],"instruction":inst,"output":d["text"],"score":score,"source":"backtranslation"}
        append_jsonl(run_dir/"candidates.jsonl", row)
        if score >= config.min_score:
            kept.append(row); append_jsonl(run_dir/"kept.jsonl", row); logger.info("KEEP %s score=%.1f", d["id"], score)
        else:
            append_jsonl(run_dir/"filtered.jsonl", {**row,"reason":"low_score"}); logger.info("FILTER %s score=%.1f", d["id"], score)
    write_json(run_dir/"run_summary.json", {"seeds":len(seeds),"segments":len(segs),"kept":len(kept)})
    logger.info("done kept=%d run_dir=%s", len(kept), run_dir)
    if len(kept)<=len(seeds) and not any(k.get("source")=="backtranslation" for k in kept):
        # still ok if seeds kept
        pass
    if not kept: raise SystemExit(1)
if __name__=="__main__": main()
