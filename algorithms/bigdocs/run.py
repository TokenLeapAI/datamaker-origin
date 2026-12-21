#!/usr/bin/env python3
"""BigDocs license filter + schema standardization (quick run; LLM-free)."""
from __future__ import annotations
import argparse, logging, os, sys
from datetime import datetime, timezone
from pathlib import Path
_PROJECT=Path(__file__).resolve().parent
sys.path.insert(0,str(_PROJECT))
from lib.config import Config, bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, load_jsonl, write_json
logger=logging.getLogger(__name__)

def setup_logging(config):
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root=logging.getLogger(); root.handlers.clear(); root.setLevel(logging.DEBUG)
    c=logging.StreamHandler(); c.setLevel(logging.INFO)
    c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s","%H:%M:%S")); root.addHandler(c)
    f=logging.FileHandler(config.run_log,"w",encoding="utf-8"); f.setLevel(logging.DEBUG)
    f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s","%H:%M:%S")); root.addHandler(f)

def standardize(d):
    return {
        "id": d["id"],
        "license": d.get("license"),
        "modality": d.get("modality"),
        "text": (d.get("text") or "").strip(),
        "image_ref": d.get("image_ref"),
        "schema": "bigdocs_v1",
    }

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--print-llm-io",action="store_true",help="No-op")
    args=ap.parse_args(); config=load_config(Path(args.config))
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir=config.output_dir/f"run-{stamp}"; config=bind_run_output_dir(config,run_dir); setup_logging(config)
    docs=load_jsonl(config.documents); allowed=set(x.lower() for x in config.allowed_licenses)
    kept=[]
    for d in docs:
        lic=(d.get("license") or "").lower()
        if lic not in allowed or not (d.get("text") or "").strip():
            append_jsonl(run_dir/"filtered.jsonl", {**d, "reason":"license_or_empty"}); logger.info("FILTER %s %s", d["id"], lic); continue
        row=standardize(d); kept.append(row); append_jsonl(run_dir/"kept.jsonl", row); logger.info("KEEP %s", d["id"])
    write_json(run_dir/"run_summary.json", {"docs":len(docs),"kept":len(kept),"allowed":sorted(allowed)})
    logger.info("done kept=%d run_dir=%s", len(kept), run_dir)
    if not kept: raise SystemExit(1)
if __name__=="__main__": main()
