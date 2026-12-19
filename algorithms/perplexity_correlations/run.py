#!/usr/bin/env python3
"""Perplexity-correlation domain selection (quick run; LLM-free)."""
from __future__ import annotations
import argparse, json, logging, sys
from datetime import datetime, timezone
from pathlib import Path
_PROJECT=Path(__file__).resolve().parent
sys.path.insert(0,str(_PROJECT))
from lib.config import Config, bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, load_jsonl, write_json, write_jsonl
from lib.stats import project_simplex_capped, spearman
logger=logging.getLogger(__name__)

def setup_logging(config):
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root=logging.getLogger(); root.handlers.clear(); root.setLevel(logging.DEBUG)
    c=logging.StreamHandler(); c.setLevel(logging.INFO)
    c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s","%H:%M:%S")); root.addHandler(c)
    f=logging.FileHandler(config.run_log,"w",encoding="utf-8"); f.setLevel(logging.DEBUG)
    f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s","%H:%M:%S")); root.addHandler(f)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--print-llm-io",action="store_true",help="No-op (LLM-free)")
    args=ap.parse_args(); config=load_config(Path(args.config))
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir=config.output_dir/f"run-{stamp}"; config=bind_run_output_dir(config,run_dir); setup_logging(config)

    logger.info("=== Stage 1: Load ===")
    docs=load_jsonl(config.documents); matrix=json.loads(config.model_matrix.read_text()); bench=json.loads(config.benchmarks.read_text())
    write_jsonl(run_dir/"loaded.jsonl", docs)
    domains=matrix["domains"]; bpb=matrix["bpb"]; errors=bench["error"]
    logger.info("docs=%d domains=%s models=%d", len(docs), domains, len(bpb))

    logger.info("=== Stage 2: Rank correlations γ ===")
    # For each domain j: correlate model BPB_j with benchmark error (both lower=better → positive γ means domain loss tracks ability)
    gammas=[]
    for j,dom in enumerate(domains):
        x=[row[j] for row in bpb]
        g=spearman(x, errors)
        gammas.append(g); logger.info("gamma[%s]=%.4f", dom, g)
    write_json(run_dir/"gamma.json", {"domains":domains,"gamma":gammas})

    logger.info("=== Stage 3: Project to capped simplex ===")
    # caps from available tokens per domain / budget
    avail={}
    for d in docs:
        avail[d["domain"]]=avail.get(d["domain"],0)+int(d.get("n_tokens",1))
    caps=[]
    for dom in domains:
        caps.append(min(1.0, avail.get(dom,0)/max(config.token_budget,1)))
    weights=project_simplex_capped(gammas, caps)
    write_json(run_dir/"weights.json", {"domains":domains,"weights":weights,"caps":caps})
    for dom,w,c in zip(domains,weights,caps):
        logger.info("weight[%s]=%.4f cap=%.4f", dom, w, c)

    logger.info("=== Stage 4: Select pages by domain weights until budget ===")
    # rank domains by weight; take pages until token budget
    order=sorted(range(len(domains)), key=lambda i: weights[i], reverse=True)
    kept=[]; filtered=[]; used=0
    selected_domains=set()
    for i in order:
        if weights[i]<=0: continue
        selected_domains.add(domains[i])
    for d in docs:
        tok=int(d.get("n_tokens",1))
        if d["domain"] in selected_domains and used+tok<=config.token_budget:
            row={**d,"decision":"keep","domain_weight":weights[domains.index(d["domain"])]}
            kept.append(row); append_jsonl(run_dir/"kept.jsonl", row); used+=tok
            logger.info("KEEP %s domain=%s tok=%d used=%d", d["id"], d["domain"], tok, used)
        else:
            row={**d,"decision":"filter","domain_weight":weights[domains.index(d["domain"])] if d["domain"] in domains else 0.0}
            filtered.append(row); append_jsonl(run_dir/"filtered.jsonl", row)
            logger.info("FILTER %s domain=%s", d["id"], d["domain"])

    write_json(run_dir/"run_summary.json", {"docs":len(docs),"kept":len(kept),"filtered":len(filtered),"tokens_used":used,"token_budget":config.token_budget,
        "artifacts":{"gamma":"gamma.json","weights":"weights.json","kept":"kept.jsonl"}})
    logger.info("done kept=%d tokens=%d run_dir=%s", len(kept), used, run_dir)
    if not kept: raise SystemExit(1)
if __name__=="__main__": main()
