#!/usr/bin/env python3
"""Diversity-aware important data selection (quick run; LLM-free)."""
from __future__ import annotations
import argparse, logging, os, sys
from datetime import datetime, timezone
from pathlib import Path
_PROJECT=Path(__file__).resolve().parent
sys.path.insert(0,str(_PROJECT))
from lib.config import Config, bind_run_output_dir, load_config
from lib.cluster import build_vocab, influence_proxy, kmeans, vec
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
    docs=load_jsonl(config.documents); refs=load_jsonl(config.reference)
    clusters, vocab, X = kmeans(docs, config.n_clusters, seed=config.seed)
    ref_vecs=[vec(r['text'], vocab) for r in refs]
    CS={cid:1.0 for cid in clusters}
    freq={cid:0 for cid in clusters}
    kept_ids=set()
    logger.info("clusters=%s", {k:len(v) for k,v in clusters.items()})
    for it in range(config.iterations):
        logger.info("=== Iter %d ===", it+1)
        top=sorted(CS.keys(), key=lambda c: CS[c], reverse=True)[:config.top_clusters]
        for cid in top:
            freq[cid]+=1
            for idx in clusters[cid]:
                inf=influence_proxy(X[idx], ref_vecs)
                append_jsonl(run_dir/"influences.jsonl", {"iter":it,"cluster":cid,"id":docs[idx]["id"],"influence":inf})
                if inf>=config.tau:
                    kept_ids.add(docs[idx]["id"])
                # reward cluster
                CS[cid]+=inf
            CS[cid]/=max(1,freq[cid])  # frequency-normalized
            logger.info("cluster %s CS=%.3f", cid, CS[cid])
    # fallback: if tau filters everyone, keep top half by influence among visited clusters
    scored=[(docs[i], influence_proxy(X[i], ref_vecs)) for i in range(len(docs))]
    if not kept_ids:
        scored_sorted=sorted(scored, key=lambda t: t[1], reverse=True)
        for d,inf in scored_sorted[:max(1,len(docs)//2)]:
            kept_ids.add(d["id"])
        logger.info("fallback top-influence keep=%d", len(kept_ids))
    kept=[]
    for d,inf in scored:
        row={**d,"influence":inf,"decision":"keep" if d["id"] in kept_ids else "filter"}
        if d["id"] in kept_ids:
            kept.append(row); append_jsonl(run_dir/"kept.jsonl", row); logger.info("KEEP %s inf=%.3f", d["id"], inf)
        else:
            append_jsonl(run_dir/"filtered.jsonl", row)
    write_json(run_dir/"run_summary.json", {"docs":len(docs),"kept":len(kept),"clusters":len(clusters),"CS":CS})
    logger.info("done kept=%d run_dir=%s", len(kept), run_dir)
    if not kept: raise SystemExit(1)
if __name__=="__main__": main()
