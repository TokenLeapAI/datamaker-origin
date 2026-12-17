#!/usr/bin/env python3
"""OptimSyn: rubric-guided synthetic QA (influence stand-in; no GRPO)."""
from __future__ import annotations
import argparse, json, logging, os, re, sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

_PROJECT=Path(__file__).resolve().parent
sys.path.insert(0,str(_PROJECT)); from lib.config import OptimSynConfig, bind_run_output_dir, load_config
from lib.influence import Space, influence_proxy
from lib.io_utils import append_jsonl, fill_prompt_template, load_jsonl_docs, load_text_prompt, load_validation
from lib.parse import parse_qa_messages, parse_rubric, valid_qa

logger=logging.getLogger(__name__)
_THINK=re.compile(r"(?is)<(?:think|thinking|reasoning)>.*?</(?:think|thinking|reasoning)>")
_ATTEMPTS=2

@dataclass
class Stats:
    docs:int=0; kept:int=0; refined:int=0; rejected:int=0; generation_failures:int=0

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

def synthesize_one(client,config,prompts,doc,domain,validation,space,print_llm_io,stats):
    rubric=chat_with_retry(client,config=config,prompt=fill_prompt_template(prompts["rubrics"], document=doc["text"], domain=domain),prompt_name="generate_rubrics",temperature=config.rubric_temperature,max_tokens=config.rubric_max_tokens,print_llm_io=print_llm_io,parse_fn=parse_rubric)
    def gen_qa(rub):
        return chat_with_retry(client,config=config,prompt=fill_prompt_template(prompts["qa"], doc=doc["text"], prompt_related=str(rub["Prompt-related"]), response_related=str(rub["Response-related"]), prompt_response_alignment=str(rub["Prompt-Response alignment"]), trainability=str(rub["Technical/trainability aspects"])),prompt_name="generate_qa",temperature=config.qa_temperature,max_tokens=config.qa_max_tokens,print_llm_io=print_llm_io,parse_fn=parse_qa_messages)
    qa=gen_qa(rubric)
    if not valid_qa(qa):
        stats.rejected+=1; append_jsonl(config.rejected_output,{"stage":"validity","doc_id":doc["id"],"qa":qa}); return
    score=influence_proxy(qa["question"]+" "+qa["answer"], validation, space)
    logger.info("doc=%s influence_proxy=%.3f", doc["id"], score)
    # optional refine loop (LLM rubric rewrite stand-in for GRPO)
    for r in range(config.refine_rounds):
        if score >= config.influence_refine_threshold: break
        stats.refined+=1
        rubric=chat_with_retry(client,config=config,prompt=fill_prompt_template(prompts["refine"], domain=domain, document=doc["text"], rubric_json=json.dumps(rubric,ensure_ascii=False), validation_examples="\n".join(f"- {v['question']}" for v in validation[:3]), influence_score=f"{score:.3f}"),prompt_name="refine_rubric",temperature=config.refine_temperature,max_tokens=config.refine_max_tokens,print_llm_io=print_llm_io,parse_fn=parse_rubric)
        qa=gen_qa(rubric)
        if not valid_qa(qa):
            stats.rejected+=1; append_jsonl(config.rejected_output,{"stage":"validity_after_refine","doc_id":doc["id"]}); return
        score=influence_proxy(qa["question"]+" "+qa["answer"], validation, space)
        logger.info("refined doc=%s influence_proxy=%.3f", doc["id"], score)
    append_jsonl(config.rubrics_output,{"doc_id":doc["id"],"domain":domain,"rubric":rubric,"influence_proxy":score})
    append_jsonl(config.qa_output,{"id":f"{doc['id']}__qa","source_doc_id":doc["id"],"domain":domain,"influence_proxy":score,"messages":qa["messages"],"question":qa["question"],"answer":qa["answer"],"model":config.model,"generated_at":datetime.now(timezone.utc).isoformat()})
    stats.kept+=1
    logger.info("KEEP %s", doc["id"])

def run_pipeline(config: OptimSynConfig, *, print_llm_io=False)->int:
    setup_logging(config)
    docs=load_jsonl_docs(config.documents)[:config.max_docs]
    validation=load_validation(config.validation)
    space=Space([v["question"]+" "+v["answer"] for v in validation]+[d["text"] for d in docs])
    prompts={"rubrics":load_text_prompt(config.prompt_rubrics_path),"qa":load_text_prompt(config.prompt_qa_path),"refine":load_text_prompt(config.prompt_refine_path)}
    client=make_client(); stats=Stats(docs=len(docs))
    for doc in docs:
        domain=doc["domain"] or config.domain
        try:
            synthesize_one(client,config,prompts,doc,domain,validation,space,print_llm_io,stats)
        except Exception as exc:
            stats.generation_failures+=1
            append_jsonl(config.rejected_output,{"stage":"pipeline","doc_id":doc["id"],"error":str(exc)})
            logger.warning("fail %s: %s", doc["id"], exc)
    logger.info("done kept=%d refined=%d rejected=%d fail=%d", stats.kept, stats.refined, stats.rejected, stats.generation_failures)
    return 0 if stats.kept else 1

def main()->int:
    ap=argparse.ArgumentParser(); ap.add_argument("--config",type=Path,required=True); ap.add_argument("--print-llm-io",action="store_true")
    args=ap.parse_args()
    try:
        return run_pipeline(bind_run_output_dir(load_config(args.config.resolve())), print_llm_io=args.print_llm_io)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr); return 1
if __name__=="__main__": raise SystemExit(main())
