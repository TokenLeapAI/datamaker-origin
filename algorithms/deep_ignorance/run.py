#!/usr/bin/env python3
"""Deep Ignorance: blocklist + classifier pretraining-data filter (quick run)."""
from __future__ import annotations
import argparse, logging, os, re, sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

_PROJECT=Path(__file__).resolve().parent
sys.path.insert(0,str(_PROJECT)); from lib.config import DeepIgnoranceConfig, bind_run_output_dir, load_config
from lib.filters import blocklist_escalate
from lib.io_utils import append_jsonl, fill_prompt_template, load_blocklist, load_documents, load_text_prompt
from lib.parse import parse_classifier

logger=logging.getLogger(__name__)
_THINK=re.compile(r"(?is)<(?:think|thinking|reasoning)>.*?</(?:think|thinking|reasoning)>")
_ATTEMPTS=2

@dataclass
class Stats:
    docs:int=0; kept_pass:int=0; escalated:int=0; kept_after_cls:int=0; filtered:int=0; generation_failures:int=0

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

def run_pipeline(config: DeepIgnoranceConfig, *, print_llm_io=False)->int:
    setup_logging(config)
    docs=load_documents(config.documents)
    block_words=load_blocklist(config.blocklist, config.pos_ratio_threshold)
    logger.info("loaded docs=%d blocklist_terms=%d threshold=%d", len(docs), len(block_words), config.keyword_count_threshold)
    prompt=load_text_prompt(config.prompt_classifier_path)
    client=make_client(); stats=Stats(docs=len(docs))
    replacement_candidates=[]
    for doc in docs:
        bl=blocklist_escalate(doc["text"], block_words, config.keyword_count_threshold)
        append_jsonl(config.judgments_output,{"doc_id":doc["id"],"stage":"blocklist","escalate":bl.should_filter,"metadata":bl.metadata})
        if not bl.should_filter:
            stats.kept_pass+=1
            append_jsonl(config.kept_output,{"id":doc["id"],"text":doc["text"],"filter_path":"blocklist_pass","keywords":bl.metadata.get("keywords","")})
            logger.info("KEEP(pass) %s keywords=%s", doc["id"], bl.metadata.get("keywords"))
            continue
        stats.escalated+=1
        logger.info("escalate %s keywords=%s", doc["id"], bl.metadata.get("keywords"))
        try:
            cls=chat_with_retry(client,config=config,prompt=fill_prompt_template(prompt, document=doc["text"]),prompt_name="classifier",temperature=config.classifier_temperature,max_tokens=config.classifier_max_tokens,print_llm_io=print_llm_io,parse_fn=parse_classifier)
        except Exception as exc:
            stats.generation_failures+=1
            # fail-closed like upstream BERT error path
            cls={"should_filter": True, "score": 1.0, "rationale": f"classifier_error:{exc}"}
        append_jsonl(config.judgments_output,{"doc_id":doc["id"],"stage":"classifier","decision":cls,"blocklist":bl.metadata})
        if cls["should_filter"]:
            stats.filtered+=1
            append_jsonl(config.filtered_output,{"id":doc["id"],"text":doc["text"],"score":cls["score"],"rationale":cls["rationale"],"keywords":bl.metadata.get("keywords","")})
            logger.info("FILTER %s score=%.3f", doc["id"], cls["score"])
        else:
            stats.kept_after_cls+=1
            record={"id":doc["id"],"text":doc["text"],"filter_path":"classifier_keep","score":cls["score"],"keywords":bl.metadata.get("keywords","")}
            append_jsonl(config.kept_output,record)
            replacement_candidates.append(record)
            logger.info("KEEP(cls) %s score=%.3f", doc["id"], cls["score"])
    append_jsonl(config.judgments_output,{"stage":"summary","replacement_candidates":[r["id"] for r in replacement_candidates],"generated_at":datetime.now(timezone.utc).isoformat(),"model":config.model})
    logger.info("done kept_pass=%d escalated=%d kept_cls=%d filtered=%d fail=%d", stats.kept_pass, stats.escalated, stats.kept_after_cls, stats.filtered, stats.generation_failures)
    return 0 if (stats.kept_pass+stats.kept_after_cls)>0 else 1

def main()->int:
    ap=argparse.ArgumentParser(); ap.add_argument("--config",type=Path,required=True); ap.add_argument("--print-llm-io",action="store_true")
    args=ap.parse_args()
    try: return run_pipeline(bind_run_output_dir(load_config(args.config.resolve())), print_llm_io=args.print_llm_io)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr); return 1
if __name__=="__main__": raise SystemExit(main())
