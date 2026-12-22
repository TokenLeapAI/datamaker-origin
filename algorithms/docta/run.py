#!/usr/bin/env python3
"""Docta-style data credibility cleaning (quick run; LLM-free)."""
from __future__ import annotations
import argparse, logging, os, sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
_PROJECT=Path(__file__).resolve().parent
sys.path.insert(0,str(_PROJECT))
from lib.config import Config, bind_run_output_dir, load_config
from lib.credibility import build_vocab, credibility_score, embed, knn_soft_label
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

    docs=load_jsonl(config.documents)
    logger.info("=== Embed + k-NN credibility ===")
    vocab=build_vocab([d["text"] for d in docs])
    embeds=[embed(d["text"], vocab) for d in docs]
    labels=[d["label"] for d in docs]
    scored=[]
    for i,d in enumerate(docs):
        soft, agree = knn_soft_label(i, embeds, labels, config.k)
        score=credibility_score(d["label"], soft, agree)
        corrected = soft if soft != d["label"] and agree >= 0.5 else d["label"]
        row={**d, "soft_label":soft, "agree":agree, "credibility":score, "corrected_label":corrected}
        scored.append(row); append_jsonl(run_dir/"scores.jsonl", row)
        logger.info("%s label=%s soft=%s cred=%.2f", d["id"], d["label"], soft, score)

    # per-class rank and keep top keep_ratio
    by=defaultdict(list)
    for r in scored: by[r["label"]].append(r)
    kept_ids=set()
    for lab, rows in by.items():
        rows_sorted=sorted(rows, key=lambda r: r["credibility"], reverse=True)
        k=max(1, int(len(rows_sorted)*config.keep_ratio))
        for r in rows_sorted[:k]: kept_ids.add(r["id"])

    kept=filtered=[]
    kept=[]; filtered=[]
    for r in scored:
        if r["id"] in kept_ids:
            out={**r, "decision":"keep", "final_label":r["corrected_label"]}
            kept.append(out); append_jsonl(run_dir/"kept.jsonl", out); logger.info("KEEP %s final=%s", r["id"], out["final_label"])
        else:
            out={**r, "decision":"filter"}
            filtered.append(out); append_jsonl(run_dir/"filtered.jsonl", out); logger.info("FILTER %s", r["id"])

    # simple credibility metric: mean score
    psi=sum(r["credibility"] for r in scored)/max(1,len(scored))
    write_json(run_dir/"run_summary.json", {"docs":len(docs),"kept":len(kept),"filtered":len(filtered),"psi":psi,"k":config.k})
    logger.info("done kept=%d psi=%.3f run_dir=%s", len(kept), psi, run_dir)
    if not kept: raise SystemExit(1)
if __name__=="__main__": main()
