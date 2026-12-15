#!/usr/bin/env python3
"""Nemotron-CC-Math: LLM clean + quality + MinHash dedup + decontam (quick run)."""
from __future__ import annotations
import argparse, logging, os, re, sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

_PROJECT=Path(__file__).resolve().parent
from openai import OpenAI

sys.path.insert(0,str(_PROJECT)); from lib.config import NemotronConfig, bind_run_output_dir, load_config
from lib.dedup import minhash_jaccard, minhash_sig, tfidf_cosine
from lib.io_utils import append_jsonl, fill_prompt_template, load_jsonl, load_text_prompt
from lib.parse import parse_clean, parse_quality

logger=logging.getLogger(__name__)
_THINK=re.compile(r"(?is)<(?:think|thinking|reasoning)>.*?</(?:think|thinking|reasoning)>")
_ATTEMPTS=2

@dataclass
class Stats:
    docs:int=0; cleaned:int=0; kept:int=0; rej_quality:int=0; rej_dedup:int=0; rej_decontam:int=0; generation_failures:int=0

def setup_logging(config):
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root=logging.getLogger(); root.handlers.clear(); root.setLevel(logging.DEBUG)
    c=logging.StreamHandler(); c.setLevel(logging.INFO); c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s","%H:%M:%S")); root.addHandler(c)
    f=logging.FileHandler(config.run_log,"w",encoding="utf-8"); f.setLevel(logging.DEBUG); f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s","%H:%M:%S")); root.addHandler(f)

DEFAULT_OPENAI_BASE_URL="https://openrouter.ai/api/v1"
def _resolve_api_key():
    v=os.environ.get("OPENAI_API_KEY","").strip()
    if not v: raise RuntimeError("Set OPENAI_API_KEY before running.")
    return v
def make_client():
    return OpenAI(api_key=_resolve_api_key(), base_url=os.environ.get("OPENAI_BASE_URL","").strip() or DEFAULT_OPENAI_BASE_URL)
def log_llm_io(kind,name,text,enabled):
    if enabled: logger.info("=== %s %s BEGIN ===\n%s\n=== %s %s END ===", name.upper(), kind, text, name.upper(), kind)
def strip_think(t): return _THINK.sub("",t).strip()

def chat_with_retry(client,*,config,prompt,prompt_name,temperature,max_tokens,print_llm_io,parse_fn):
    last=None
    for attempt in range(1,_ATTEMPTS+1):
        log_llm_io("PROMPT",prompt_name,prompt,print_llm_io)
        try:
            resp=client.chat.completions.create(model=config.model,messages=[{"role":"user","content":prompt}],temperature=temperature,max_tokens=max_tokens)
            raw=""
            if resp.choices:
                message=resp.choices[0].message
                raw=(message.content if message is not None else None) or ""
            if not isinstance(raw,str): raw=str(raw)
        except Exception as exc:
            last=exc; logger.warning("%s fail %d: %s",prompt_name,attempt,exc); continue
        text=strip_think(raw); log_llm_io("RESPONSE",prompt_name,text,print_llm_io)
        try: return parse_fn(text)
        except Exception as exc:
            last=exc; logger.warning("%s parse fail %d: %s",prompt_name,attempt,exc)
    raise last

def run_pipeline(config: NemotronConfig, *, print_llm_io=False)->int:
    setup_logging(config)
    docs=load_jsonl(config.documents)
    benchmarks=[b.get("text") or b.get("question") for b in load_jsonl(config.benchmarks)]
    benchmarks=[t for t in benchmarks if isinstance(t,str) and t.strip()]
    prompts={"clean":load_text_prompt(config.prompt_clean_path),"quality":load_text_prompt(config.prompt_quality_path)}
    client=make_client(); stats=Stats(docs=len(docs))
    kept_sigs=[]
    logger.info("loaded docs=%d benchmarks=%d (lynx-render assumed in fixtures)", len(docs), len(benchmarks))
    for doc in docs:
        try:
            cleaned=chat_with_retry(client,config=config,prompt=fill_prompt_template(prompts["clean"], document=doc["text"]),prompt_name="clean",temperature=config.clean_temperature,max_tokens=config.clean_max_tokens,print_llm_io=print_llm_io,parse_fn=parse_clean)
        except Exception as exc:
            stats.generation_failures+=1; append_jsonl(config.rejected_output,{"stage":"clean","id":doc.get("id"),"error":str(exc)}); continue
        stats.cleaned+=1
        append_jsonl(config.cleaned_output,{"id":doc["id"],"url":doc.get("url"),"cleaned_text":cleaned["cleaned_text"],"notes":cleaned["notes"]})
        try:
            q=chat_with_retry(client,config=config,prompt=fill_prompt_template(prompts["quality"], document=cleaned["cleaned_text"]),prompt_name="quality",temperature=config.quality_temperature,max_tokens=config.quality_max_tokens,print_llm_io=print_llm_io,parse_fn=parse_quality)
        except Exception as exc:
            stats.generation_failures+=1; append_jsonl(config.rejected_output,{"stage":"quality","id":doc.get("id"),"error":str(exc)}); continue
        if q["score"] < config.min_quality:
            stats.rej_quality+=1; append_jsonl(config.rejected_output,{"stage":"quality_filter","id":doc["id"],"score":q["score"],"rationale":q["rationale"]}); logger.info("reject quality %s score=%d", doc["id"], q["score"]); continue
        sig=minhash_sig(cleaned["cleaned_text"])
        if any(minhash_jaccard(sig, prev)>=config.minhash_threshold for prev in kept_sigs):
            stats.rej_dedup+=1; append_jsonl(config.rejected_output,{"stage":"dedup","id":doc["id"]}); logger.info("reject dedup %s", doc["id"]); continue
        if any(tfidf_cosine(cleaned["cleaned_text"], b)>=config.decontam_threshold for b in benchmarks):
            stats.rej_decontam+=1; append_jsonl(config.rejected_output,{"stage":"decontam","id":doc["id"]}); logger.info("reject decontam %s", doc["id"]); continue
        append_jsonl(config.corpus_output,{"id":doc["id"],"url":doc.get("url"),"text":cleaned["cleaned_text"],"quality_score":q["score"],"model":config.model,"generated_at":datetime.now(timezone.utc).isoformat()})
        kept_sigs.append(sig); stats.kept+=1
        logger.info("KEEP %s score=%d", doc["id"], q["score"])
    logger.info("done kept=%d cleaned=%d q_rej=%d dedup=%d decontam=%d fail=%d", stats.kept, stats.cleaned, stats.rej_quality, stats.rej_dedup, stats.rej_decontam, stats.generation_failures)
    return 0 if stats.kept else 1

def main()->int:
    ap=argparse.ArgumentParser(); ap.add_argument("--config",type=Path,required=True); ap.add_argument("--print-llm-io",action="store_true")
    args=ap.parse_args()
    try: return run_pipeline(bind_run_output_dir(load_config(args.config.resolve())), print_llm_io=args.print_llm_io)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr); return 1
if __name__=="__main__": raise SystemExit(main())
