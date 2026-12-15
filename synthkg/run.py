#!/usr/bin/env python3
"""SynthKG: chunk → decontextualize → entities → propositions (quick run)."""
from __future__ import annotations
import argparse, json, logging, os, re, sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

_PROJECT=Path(__file__).resolve().parent
sys.path.insert(0,str(_PROJECT)); from lib.chunk import chunk_document, rouge1_f1
from lib.config import SynthKGConfig, bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, fill_prompt_template, load_documents, load_text_prompt
from lib.parse import parse_decontext, parse_entities, parse_propositions

logger=logging.getLogger(__name__)
_THINK=re.compile(r"(?is)<(?:think|thinking|reasoning)>.*?</(?:think|thinking|reasoning)>")
_ATTEMPTS=2

@dataclass
class Stats:
    docs:int=0; chunks:int=0; kept_docs:int=0; rejected_chunks:int=0; generation_failures:int=0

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

def process_doc(client,config,prompts,doc,print_llm_io,stats):
    chunks=chunk_document(doc["text"], config.max_chars_per_chunk)
    stats.chunks += len(chunks)
    logger.info("doc=%s chunks=%d", doc["id"], len(chunks))
    prior=""; all_entities=[]; all_items=[]; processed=[]
    for i,chunk in enumerate(chunks):
        text=chunk
        if i>0:
            try:
                rewritten=chat_with_retry(client,config=config,prompt=fill_prompt_template(prompts["decontext"], prior_context=prior or "(none)", chunk=chunk),prompt_name="decontext",temperature=config.temperature,max_tokens=config.max_tokens,print_llm_io=print_llm_io,parse_fn=parse_decontext)
            except Exception as exc:
                stats.generation_failures+=1; append_jsonl(config.rejected_output,{"stage":"decontext","doc_id":doc["id"],"chunk":i,"error":str(exc)}); rewritten=chunk
            score=rouge1_f1(chunk, rewritten)
            if score < config.rouge1_threshold:
                stats.rejected_chunks+=1
                append_jsonl(config.rejected_output,{"stage":"rouge_filter","doc_id":doc["id"],"chunk":i,"rouge1":score,"original":chunk,"rewritten":rewritten})
                logger.info("reject chunk %d rouge1=%.3f", i, score)
                # keep original if rewrite diverges too much
                text=chunk
            else:
                text=rewritten
        try:
            ents=chat_with_retry(client,config=config,prompt=fill_prompt_template(prompts["entities"], text=text),prompt_name="entities",temperature=config.temperature,max_tokens=config.max_tokens,print_llm_io=print_llm_io,parse_fn=parse_entities)
        except Exception as exc:
            stats.generation_failures+=1; append_jsonl(config.rejected_output,{"stage":"entities","doc_id":doc["id"],"chunk":i,"error":str(exc)}); ents=[]
        try:
            items=chat_with_retry(client,config=config,prompt=fill_prompt_template(prompts["propositions"], text=text, entities_json=json.dumps(ents,ensure_ascii=False)),prompt_name="propositions",temperature=config.temperature,max_tokens=config.max_tokens,print_llm_io=print_llm_io,parse_fn=parse_propositions)
        except Exception as exc:
            stats.generation_failures+=1; append_jsonl(config.rejected_output,{"stage":"propositions","doc_id":doc["id"],"chunk":i,"error":str(exc)}); items=[]
        all_entities.extend(ents); all_items.extend(items)
        processed.append({"chunk_index":i,"text":text,"entities":ents,"relations":items})
        prior = (prior+" "+text).strip()[-800:]
    # dedup entities by name
    seen=set(); uniq_ents=[]
    for e in all_entities:
        key=e["name"].lower()
        if key in seen: continue
        seen.add(key); uniq_ents.append(e)
    append_jsonl(config.kg_output,{
        "id":doc["id"],
        "source_text":doc["text"],
        "entities":uniq_ents,
        "relations":all_items,
        "chunks":processed,
        "model":config.model,
        "generated_at":datetime.now(timezone.utc).isoformat(),
    })
    stats.kept_docs+=1
    logger.info("KEEP %s entities=%d relations=%d", doc["id"], len(uniq_ents), len(all_items))

def run_pipeline(config: SynthKGConfig, *, print_llm_io=False)->int:
    setup_logging(config)
    docs=load_documents(config.documents)[:config.max_docs]
    prompts={"decontext":load_text_prompt(config.prompt_decontext_path),"entities":load_text_prompt(config.prompt_entities_path),"propositions":load_text_prompt(config.prompt_propositions_path)}
    client=make_client(); stats=Stats(docs=len(docs))
    for doc in docs:
        try: process_doc(client,config,prompts,doc,print_llm_io,stats)
        except Exception as exc:
            stats.generation_failures+=1; append_jsonl(config.rejected_output,{"stage":"doc","doc_id":doc["id"],"error":str(exc)}); logger.warning("doc fail %s: %s", doc["id"], exc)
    logger.info("done kept=%d chunks=%d rej_chunks=%d fail=%d", stats.kept_docs, stats.chunks, stats.rejected_chunks, stats.generation_failures)
    return 0 if stats.kept_docs else 1

def main()->int:
    ap=argparse.ArgumentParser(); ap.add_argument("--config",type=Path,required=True); ap.add_argument("--print-llm-io",action="store_true")
    args=ap.parse_args()
    try: return run_pipeline(bind_run_output_dir(load_config(args.config.resolve())), print_llm_io=args.print_llm_io)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr); return 1
if __name__=="__main__": raise SystemExit(main())
