#!/usr/bin/env python3
"""PDS: PMP-inspired pretraining data selection (quick run)."""
from __future__ import annotations
import argparse, logging, os, random, sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT))

from lib.config import Config, bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.parse import parse_score
from lib.scorer import build_vocab, fit_ridge, gumbel_topk, predict, vectorize
from openai import OpenAI

logger = logging.getLogger(__name__)
_ATTEMPTS = 2

def setup_logging(config: Config) -> None:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger(); root.handlers.clear(); root.setLevel(logging.DEBUG)
    c = logging.StreamHandler(); c.setLevel(logging.INFO)
    c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(c)
    f = logging.FileHandler(config.run_log, "w", encoding="utf-8"); f.setLevel(logging.DEBUG)
    f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(f)

DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"

def _resolve_api_key() -> str:
    v = os.environ.get("OPENAI_API_KEY", "").strip()
    if not v:
        raise RuntimeError("Set OPENAI_API_KEY before running.")
    return v

def make_client() -> OpenAI:
    return OpenAI(api_key=_resolve_api_key(), base_url=os.environ.get("OPENAI_BASE_URL", "").strip() or DEFAULT_OPENAI_BASE_URL)

def log_io(kind, name, text, enabled):
    if enabled:
        logger.info("=== %s %s BEGIN ===\n%s\n=== %s %s END ===", name.upper(), kind, text, name.upper(), kind)

def chat_score(client, *, prompt, name, model, temperature, max_tokens, reasoning, print_llm_io):
    last=None
    for attempt in range(1, _ATTEMPTS+1):
        log_io("PROMPT", name, prompt, print_llm_io)
        try:
            resp = client.chat.completions.create(model=model, messages=[{"role":"user","content":prompt}], temperature=temperature, max_tokens=max_tokens)
            raw = (resp.choices[0].message.content or "") if resp.choices else ""
        except Exception as exc:
            last=exc; logger.warning("%s fail %d: %s", name, attempt, exc); continue
        if not isinstance(raw, str): raw=str(raw)
        log_io("RESPONSE", name, raw, print_llm_io)
        sc = parse_score(raw)
        if sc is not None: return sc, raw
        logger.warning("%s parse fail %d", name, attempt)
    logger.warning("%s gave up: %s", name, last)
    return None, ""

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config", required=True); ap.add_argument("--print-llm-io", action="store_true")
    args=ap.parse_args()
    config=load_config(Path(args.config))
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir=config.output_dir/f"run-{stamp}"
    config=bind_run_output_dir(config, run_dir)
    setup_logging(config)

    logger.info("=== Stage 1: Load ===")
    docs=load_jsonl(config.documents)
    downstream=load_jsonl(config.downstream)
    write_jsonl(run_dir/"loaded_docs.jsonl", docs)
    write_jsonl(run_dir/"downstream.jsonl", downstream)
    down_txt="\n".join(f"- {d.get('text','')}" for d in downstream)
    logger.info("docs=%d downstream=%d", len(docs), len(downstream))

    logger.info("=== Stage 2: Proxy sample ===")
    rng=random.Random(config.seed)
    n_prx=max(2, int(len(docs)*config.proxy_fraction))
    n_prx=min(n_prx, len(docs))
    proxy=rng.sample(docs, n_prx)
    write_jsonl(run_dir/"proxy.jsonl", proxy)
    logger.info("proxy=%d ids=%s", len(proxy), [d["id"] for d in proxy])

    logger.info("=== Stage 3: Proxy scores (PMP stand-in) ===")
    client=make_client()
    prompt_t=load_text_prompt(config.project_root, "proxy_score")
    proxy_scores=[]
    for d in proxy:
        sc, raw = chat_score(client, prompt=fill(prompt_t, downstream=down_txt, text=d["text"]), name=f"proxy_{d['id']}",
                             model=config.model, temperature=config.temperature, max_tokens=config.max_tokens,
                             reasoning=config.reasoning, print_llm_io=args.print_llm_io)
        row={"id":d["id"], "text":d["text"], "gamma_proxy":sc, "raw":raw[:300]}
        proxy_scores.append(row); append_jsonl(run_dir/"proxy_scores.jsonl", row)
        logger.info("proxy score %s gamma=%s", d["id"], sc)

    usable=[r for r in proxy_scores if r["gamma_proxy"] is not None]
    if len(usable)<2:
        raise SystemExit("need >=2 proxy scores")

    logger.info("=== Stage 4: Fit BoW scorer + infer ===")
    vocab=build_vocab([r["text"] for r in usable])
    X=[vectorize(r["text"], vocab) for r in usable]
    y=[float(r["gamma_proxy"]) for r in usable]
    w=fit_ridge(X,y)
    write_json(run_dir/"scorer.json", {"vocab":vocab, "weights":w})
    scored=[]
    for d in docs:
        pred=predict(w, vectorize(d["text"], vocab))
        row={"id":d["id"], "text":d["text"], "score":pred}
        scored.append(row); append_jsonl(run_dir/"scores.jsonl", row)
        logger.info("score %s=%.3f", d["id"], pred)

    logger.info("=== Stage 5: Gumbel-Top-K ===")
    k=max(1, int(len(scored)*config.selection_ratio))
    idxs=gumbel_topk([r["score"] for r in scored], k, config.gumbel_tau, config.seed)
    keep_ids={scored[i]["id"] for i in idxs}
    kept=filtered=[]
    kept=[]; filtered=[]
    for r in scored:
        if r["id"] in keep_ids:
            r2={**r,"decision":"keep"}; kept.append(r2); append_jsonl(run_dir/"kept.jsonl", r2); logger.info("KEEP %s %.3f", r["id"], r["score"])
        else:
            r2={**r,"decision":"filter"}; filtered.append(r2); append_jsonl(run_dir/"filtered.jsonl", r2); logger.info("FILTER %s %.3f", r["id"], r["score"])

    summary={"docs":len(docs),"proxy":len(proxy),"kept":len(kept),"filtered":len(filtered),
             "selection_ratio":config.selection_ratio,"gumbel_tau":config.gumbel_tau,"model":config.model,
             "artifacts":{"proxy_scores":"proxy_scores.jsonl","scores":"scores.jsonl","kept":"kept.jsonl","filtered":"filtered.jsonl"}}
    write_json(run_dir/"run_summary.json", summary)
    logger.info("done kept=%d run_dir=%s", len(kept), run_dir)
    if not kept: raise SystemExit(1)

if __name__=="__main__":
    main()
