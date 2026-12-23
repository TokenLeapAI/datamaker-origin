#!/usr/bin/env python3
"""SILO open-license corpus curation (quick run; LLM-free)."""
from __future__ import annotations
import argparse, logging, os, sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
_PROJECT=Path(__file__).resolve().parent
sys.path.insert(0,str(_PROJECT))
from lib.config import Config, bind_run_output_dir, load_config
from lib.dedup import jaccard, ngrams
from lib.io_utils import append_jsonl, load_jsonl, write_json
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
    docs=load_jsonl(config.documents); allowed=set(config.allowed_licenses)
    logger.info("=== License filter ===")
    licensed=[]
    for d in docs:
        if d.get("license") in allowed:
            licensed.append(d); logger.info("LICENSE KEEP %s %s", d["id"], d["license"])
        else:
            append_jsonl(run_dir/"filtered.jsonl", {**d,"reason":"license"}); logger.info("LICENSE DROP %s", d["id"])
    logger.info("=== Dedup ===")
    kept=[]; seen=[]
    for d in licensed:
        ng=ngrams(d["text"], config.ngram_n)
        if any(jaccard(ng,s)>=config.dedup_jaccard for s in seen):
            append_jsonl(run_dir/"filtered.jsonl", {**d,"reason":"dedup"}); logger.info("DEDUP DROP %s", d["id"]); continue
        seen.append(ng); kept.append(d)
    logger.info("=== Domain reweight ===")
    dom_counts=Counter(d["domain"] for d in kept); total=max(1,len(kept))
    out=[]
    for d in kept:
        frac=dom_counts[d["domain"]]/total
        weight=config.upsample if frac < config.rare_domain_threshold else 1.0
        row={**d,"domain_frac":frac,"sample_weight":weight}
        out.append(row); append_jsonl(run_dir/"kept.jsonl", row); logger.info("KEEP %s w=%.1f", d["id"], weight)
    write_json(run_dir/"run_summary.json", {"docs":len(docs),"licensed":len(licensed),"kept":len(out),"domains":dict(dom_counts)})
    logger.info("done kept=%d run_dir=%s", len(out), run_dir)
    if not out: raise SystemExit(1)
if __name__=="__main__": main()
