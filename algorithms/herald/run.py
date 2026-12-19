#!/usr/bin/env python3
"""Herald NL annotation for Lean-like statements (quick run)."""
from __future__ import annotations
import argparse, logging, os, sys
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
        log_io("RESPONSE",name,raw,print_llm_io); return raw.strip()
    raise RuntimeError(f"{name}: {last}")

def topo(docs):
    by={d["id"]:d for d in docs}; seen=set(); out=[]
    def visit(i):
        if i in seen: return
        for dep in by[i].get("deps") or []:
            if dep in by: visit(dep)
        seen.add(i); out.append(by[i])
    for d in docs: visit(d["id"])
    return out

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--print-llm-io",action="store_true")
    args=ap.parse_args(); config=load_config(Path(args.config))
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir=config.output_dir/f"run-{stamp}"; config=bind_run_output_dir(config,run_dir); setup_logging(config)
    client=make_client(); docs=topo(load_jsonl(config.documents)); write_jsonl(run_dir/"ordered.jsonl", docs)
    p_inf=load_text_prompt(config.project_root,"informalize"); p_aug=load_text_prompt(config.project_root,"augment"); p_nli=load_text_prompt(config.project_root,"nli_check")
    informal={}; kept=[]; filtered=[]
    logger.info("=== Informalize in dependency order ===")
    for d in docs:
        deps_txt="\n".join(f"- {dep}: {informal.get(dep,'(pending)')}" for dep in (d.get("deps") or [])) or "(none)"
        nl=chat(client,prompt=fill(p_inf,deps=deps_txt,formal=d["formal"]),name=f"inf_{d['id']}",
                model=config.model,temperature=config.temperature,max_tokens=config.max_tokens,reasoning=config.reasoning,print_llm_io=args.print_llm_io)
        informal[d["id"]]=nl
        aug=chat(client,prompt=fill(p_aug,text=nl),name=f"aug_{d['id']}",
                 model=config.model,temperature=config.temperature,max_tokens=config.max_tokens,reasoning=config.reasoning,print_llm_io=args.print_llm_io)
        judge=chat(client,prompt=fill(p_nli,a=nl,b=aug),name=f"nli_{d['id']}",
                   model=config.model,temperature=0.0,max_tokens=8,reasoning=config.reasoning,print_llm_io=args.print_llm_io)
        ok=judge.strip().lower().startswith("y")
        row={"id":d["id"],"formal":d["formal"],"informal":nl,"augmented":aug,"nli_ok":ok,"nli_raw":judge}
        append_jsonl(run_dir/"pairs_raw.jsonl", row)
        if ok:
            kept.append(row); append_jsonl(run_dir/"kept.jsonl", row); logger.info("KEEP %s", d["id"])
        else:
            # still keep original informal if NLI fails on aug
            row2={**row,"augmented":None,"decision":"keep_original_only"}
            kept.append(row2); append_jsonl(run_dir/"kept.jsonl", row2)
            filtered.append(row); append_jsonl(run_dir/"filtered_aug.jsonl", row)
            logger.info("KEEP original only %s (aug failed NLI)", d["id"])
    write_json(run_dir/"run_summary.json", {"docs":len(docs),"kept":len(kept),"model":config.model})
    logger.info("done kept=%d run_dir=%s", len(kept), run_dir)
    if not kept: raise SystemExit(1)
if __name__=="__main__": main()
