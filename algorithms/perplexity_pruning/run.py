#!/usr/bin/env python3
"""Perplexity-based data pruning with small reference (quick run; LLM-free)."""
from __future__ import annotations
import argparse, logging, os, random, sys
from datetime import datetime, timezone
from pathlib import Path
_PROJECT=Path(__file__).resolve().parent
sys.path.insert(0,str(_PROJECT))
from lib.config import Config, bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, load_jsonl, write_json, write_jsonl
from lib.ppl import fit_unigram, nll, ppl, select_band
logger=logging.getLogger(__name__)

def setup_logging(config):
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root=logging.getLogger(); root.handlers.clear(); root.setLevel(logging.DEBUG)
    c=logging.StreamHandler(); c.setLevel(logging.INFO)
    c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s","%H:%M:%S")); root.addHandler(c)
    f=logging.FileHandler(config.run_log,"w",encoding="utf-8"); f.setLevel(logging.DEBUG)
    f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s","%H:%M:%S")); root.addHandler(f)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--print-llm-io",action="store_true",help="No-op")
    args=ap.parse_args(); config=load_config(Path(args.config))
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir=config.output_dir/f"run-{stamp}"; config=bind_run_output_dir(config,run_dir); setup_logging(config)
    docs=load_jsonl(config.documents); write_jsonl(run_dir/"loaded.jsonl", docs)
    rng=random.Random(config.seed)
    n_ref=max(1,int(len(docs)*config.ref_fraction)); n_ref=min(n_ref,len(docs)-1) if len(docs)>1 else 1
    ref_ids=set(rng.sample([d["id"] for d in docs], n_ref))
    d_ref=[d for d in docs if d["id"] in ref_ids]
    d_train=[d for d in docs if d["id"] not in ref_ids]
    write_jsonl(run_dir/"d_ref.jsonl", d_ref); write_jsonl(run_dir/"d_train.jsonl", d_train)
    logger.info("=== Split ref=%d train=%d criterion=%s rate=%.2f ===", len(d_ref), len(d_train), config.criterion, config.selection_rate)
    priors, unk = fit_unigram([d["text"] for d in d_ref])
    write_json(run_dir/"ref_priors.json", {"vocab":len(priors)})
    scores=[]
    for i,d in enumerate(d_train):
        val=ppl(nll(d["text"], priors, unk))
        scores.append((i,val)); append_jsonl(run_dir/"scores.jsonl", {"id":d["id"],"ppl":val})
        logger.info("ppl %s=%.3f", d["id"], val)
    keep_idx=select_band(scores, config.selection_rate, config.criterion)
    kept=filtered=[]
    kept=[]; filtered=[]
    for i,d in enumerate(d_train):
        p=next(p for j,p in scores if j==i)
        row={**d,"ppl":p,"decision":"keep" if i in keep_idx else "filter"}
        if i in keep_idx:
            kept.append(row); append_jsonl(run_dir/"kept.jsonl", row); logger.info("KEEP %s", d["id"])
        else:
            filtered.append(row); append_jsonl(run_dir/"filtered.jsonl", row); logger.info("FILTER %s", d["id"])
    write_json(run_dir/"run_summary.json", {"ref":len(d_ref),"train":len(d_train),"kept":len(kept),"criterion":config.criterion,"selection_rate":config.selection_rate})
    logger.info("done kept=%d run_dir=%s", len(kept), run_dir)
    if not kept: raise SystemExit(1)
if __name__=="__main__": main()
