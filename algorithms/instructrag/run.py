#!/usr/bin/env python3
"""InstructRAG rationale synthesis (quick run)."""
from __future__ import annotations
import argparse, logging, os, sys
from datetime import datetime, timezone
from pathlib import Path
_PROJECT=Path(__file__).resolve().parent
sys.path.insert(0,str(_PROJECT))
from lib.config import Config, bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, fill, load_jsonl, load_text_prompt, write_json
from lib.retrieve import topk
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
    client=make_client(); qa=load_jsonl(config.qa); corpus=load_jsonl(config.corpus)
    prompt=load_text_prompt(config.project_root,"rationale"); kept=[]
    for q in qa:
        docs=topk(q["question"], corpus, config.top_k)
        docs_txt="\n".join(f"[{d['id']}] {d['text']}" for d in docs)
        rat=chat(client,prompt=fill(prompt,question=q["question"],answer=q["answer"],docs=docs_txt),name=f"rat_{q['id']}",
                 model=config.model,temperature=config.temperature,max_tokens=config.max_tokens,reasoning=config.reasoning,print_llm_io=args.print_llm_io)
        ok=q["answer"].lower() in rat.lower()
        row={**q,"retrieved":[d["id"] for d in docs],"rationale":rat,"consistent":ok}
        append_jsonl(run_dir/"pairs_raw.jsonl", row)
        if ok:
            kept.append(row); append_jsonl(run_dir/"kept.jsonl", row); logger.info("KEEP %s", q["id"])
        else:
            append_jsonl(run_dir/"filtered.jsonl", row); logger.info("FILTER %s inconsistent", q["id"])
    write_json(run_dir/"run_summary.json", {"qa":len(qa),"kept":len(kept)})
    if not kept: raise SystemExit(1)
    logger.info("done kept=%d run_dir=%s", len(kept), run_dir)
if __name__=="__main__": main()
