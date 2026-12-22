#!/usr/bin/env python3
"""DFN-style image-text alignment filtering (quick run; LLM-free)."""
from __future__ import annotations
import argparse, logging, os, sys
from datetime import datetime, timezone
from pathlib import Path
_PROJECT=Path(__file__).resolve().parent
sys.path.insert(0,str(_PROJECT))
from lib.config import Config, bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, load_jsonl, write_json
from lib.score import cos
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
    docs=load_jsonl(config.documents)
    scored=[]
    for d in docs:
        s=cos(d.get("image_caption",""), d.get("text",""))
        row={**d,"align_score":s}; scored.append(row); append_jsonl(run_dir/"scores.jsonl", row); logger.info("%s score=%.3f", d["id"], s)
    scored_sorted=sorted(scored, key=lambda r: r["align_score"], reverse=True)
    k=max(1,int(len(scored_sorted)*config.keep_ratio))
    keep_ids={r["id"] for r in scored_sorted[:k]}
    kept=[]
    for r in scored:
        if r["id"] in keep_ids:
            kept.append(r); append_jsonl(run_dir/"kept.jsonl", r); logger.info("KEEP %s", r["id"])
        else:
            append_jsonl(run_dir/"filtered.jsonl", r); logger.info("FILTER %s", r["id"])
    write_json(run_dir/"run_summary.json", {"docs":len(docs),"kept":len(kept),"keep_ratio":config.keep_ratio})
    logger.info("done kept=%d run_dir=%s", len(kept), run_dir)
    if not kept: raise SystemExit(1)
if __name__=="__main__": main()
