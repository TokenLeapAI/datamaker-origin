#!/usr/bin/env python3
"""QUEST query-centric long-context pack synthesis (quick run)."""
from __future__ import annotations
import argparse, logging, os, random, sys
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter

_PROJECT=Path(__file__).resolve().parent
sys.path.insert(0,str(_PROJECT))
from lib.config import Config, bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.keywords import build_inverted, extract_keywords, parse_queries, split_indexes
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
    args=ap.parse_args()
    config=load_config(Path(args.config))
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir=config.output_dir/f"run-{stamp}"
    config=bind_run_output_dir(config, run_dir); setup_logging(config)
    client=make_client(); prompt_t=load_text_prompt(config.project_root,"doc2query")
    rng=random.Random(config.seed)

    logger.info("=== Stage 1: Load ===")
    docs=load_jsonl(config.documents); write_jsonl(run_dir/"loaded.jsonl", docs)
    by_id={d["id"]:d for d in docs}

    logger.info("=== Stage 2: Query prediction ===")
    queries_rows=[]; doc_kws={}
    for d in docs:
        raw=chat(client,prompt=fill(prompt_t,n=config.queries_per_doc,text=d["text"]),name=f"q_{d['id']}",
                 model=config.model,temperature=config.temperature,max_tokens=config.max_tokens,
                 reasoning=config.reasoning,print_llm_io=args.print_llm_io)
        qs=parse_queries(raw, config.queries_per_doc)
        kws=[]
        for q in qs: kws.extend(extract_keywords(q))
        # unique preserve order
        seen=set(); uk=[]
        for k in kws:
            if k not in seen: seen.add(k); uk.append(k)
        doc_kws[d["id"]]=uk
        row={"id":d["id"],"queries":qs,"keywords":uk}
        queries_rows.append(row); append_jsonl(run_dir/"queries.jsonl", row)
        logger.info("queries %s %s kws=%s", d["id"], qs, uk)

    logger.info("=== Stage 3-4: Inverted index + split ===")
    inv=build_inverted(doc_kws)
    short_idx, long_idx = split_indexes(inv, config.long_index_min_docs)
    write_json(run_dir/"inverted_index.json", {"all":inv,"short":short_idx,"long":long_idx})
    logger.info("keywords=%d long=%d short=%d", len(inv), len(long_idx), len(short_idx))

    logger.info("=== Stage 5: Sample + concat packs (oversample short) ===")
    # oversample: weight short-index keywords higher
    keys=list(inv.keys())
    if not keys:
        raise SystemExit("no keywords")
    weights=[]
    for k in keys:
        weights.append(3.0 if k in short_idx else 1.0)
    packs=[]
    for i in range(config.packs):
        # pick keyword then docs
        k=rng.choices(keys, weights=weights, k=1)[0]
        doc_ids=list(inv[k])
        rng.shuffle(doc_ids)
        parts=[]; used=[]
        for did in doc_ids:
            parts.append(by_id[did]["text"]); used.append(did)
            if sum(len(p) for p in parts) >= config.target_chars: break
        # if still short, add random docs
        while sum(len(p) for p in parts) < config.target_chars and len(used)<len(docs):
            cand=[d["id"] for d in docs if d["id"] not in used]
            if not cand: break
            did=rng.choice(cand); parts.append(by_id[did]["text"]); used.append(did)
        text="\n\n".join(parts)
        row={"pack_id":f"p{i+1}","keyword":k,"doc_ids":used,"text":text,"n_chars":len(text)}
        packs.append(row); append_jsonl(run_dir/"packs.jsonl", row); append_jsonl(run_dir/"kept.jsonl", row)
        logger.info("PACK %s key=%s docs=%s chars=%d", row["pack_id"], k, used, len(text))

    summary={"docs":len(docs),"keywords":len(inv),"packs":len(packs),"target_chars":config.target_chars,"model":config.model,
             "artifacts":{"queries":"queries.jsonl","inverted_index":"inverted_index.json","packs":"packs.jsonl","kept":"kept.jsonl"}}
    write_json(run_dir/"run_summary.json", summary)
    logger.info("done packs=%d run_dir=%s", len(packs), run_dir)
    if not packs: raise SystemExit(1)

if __name__=="__main__":
    main()
