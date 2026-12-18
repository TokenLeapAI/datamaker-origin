#!/usr/bin/env python3
"""Ask-LLM + Density sampling for data-efficient LLM pretraining curation (quick run)."""
from __future__ import annotations
import argparse, logging, os, random, sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT=Path(__file__).resolve().parent
from openai import OpenAI

sys.path.insert(0,str(_PROJECT))
from lib.config import Config, bind_run_output_dir, load_config
from lib.density import density_scores, ips_sample
from lib.io_utils import append_jsonl, fill, load_jsonl, load_text_prompt, write_json
from lib.parse import parse_yes_prob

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
    if not v: raise RuntimeError("Set OPENAI_API_KEY before running.")
    return v
def make_client():
    return OpenAI(api_key=_resolve_api_key(), base_url=os.environ.get("OPENAI_BASE_URL","").strip() or DEFAULT_OPENAI_BASE_URL)
def log_io(kind,name,text,enabled):
    if enabled: logger.info("=== %s %s BEGIN ===\n%s\n=== %s %s END ===", name.upper(), kind, text, name.upper(), kind)

def chat_yes(client,*,config,prompt,prompt_name,temperature,max_tokens,print_llm_io):
    last=None
    for attempt in range(1,_ATTEMPTS+1):
        log_io("PROMPT",prompt_name,prompt,print_llm_io)
        try:
            resp=client.chat.completions.create(model=config.model,messages=[{"role":"user","content":prompt}],temperature=temperature,max_tokens=max_tokens)
            raw=""
            if resp.choices:
                message=resp.choices[0].message
                raw=(message.content if message is not None else None) or ""
            if not isinstance(raw,str): raw=str(raw)
        except Exception as exc:
            last=exc; logger.warning("%s fail %d: %s",prompt_name,attempt,exc); continue
        log_io("RESPONSE",prompt_name,raw,print_llm_io)
        return parse_yes_prob(raw), raw
    raise RuntimeError(f"{prompt_name}: {last}")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--print-llm-io",action="store_true")
    args=ap.parse_args()
    config=load_config(Path(args.config))
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    config=bind_run_output_dir(config, config.output_dir/f"run-{stamp}")
    setup_logging(config)

    docs=load_jsonl(config.documents)
    prompt_t=load_text_prompt(config.project_root, config.prompt_ask)
    client=make_client()

    ask_scores=[]
    for d in docs:
        try:
            score, raw = chat_yes(client, config=config, prompt=fill(prompt_t, document=d["text"]), prompt_name=f"ask_{d['id']}",
                                  temperature=config.temperature, max_tokens=config.max_tokens, print_llm_io=args.print_llm_io)
        except Exception as exc:
            score, raw = 0.0, str(exc); logger.warning("ask fail %s: %s", d["id"], exc)
        ask_scores.append(score)
        append_jsonl(config.scores_output, {"id": d["id"], "askllm_score": score, "raw": raw[:200]})
        logger.info("ASK %s score=%.2f", d["id"], score)

    # top-k by ask score
    k=max(1, int(round(len(docs)*config.askllm_keep_ratio)))
    order=sorted(range(len(docs)), key=lambda i: ask_scores[i], reverse=True)[:k]
    ask_keep={docs[i]["id"] for i in order}
    for i in order:
        append_jsonl(config.askllm_kept_output, {"id": docs[i]["id"], "text": docs[i]["text"], "askllm_score": ask_scores[i]})
        logger.info("ASK-KEEP %s", docs[i]["id"])

    dens=density_scores([d["text"] for d in docs], config.density_bandwidth)
    for i,d in enumerate(docs):
        append_jsonl(config.scores_output, {"id": d["id"], "density": dens[i]})
        logger.info("DENSITY %s=%.4f", d["id"], dens[i])
    dens_keep=ips_sample([d["id"] for d in docs], dens, config.density_keep_ratio, random.Random(0))
    for d in docs:
        if d["id"] in dens_keep:
            append_jsonl(config.density_kept_output, {"id": d["id"], "text": d["text"], "density": dens[[x["id"] for x in docs].index(d["id"])]})
            logger.info("DENSITY-KEEP %s", d["id"])

    summary={"docs": len(docs), "askllm_kept": len(ask_keep), "density_kept": len(dens_keep)}
    write_json(config.run_dir/"run_summary.json", summary)
    logger.info("done %s", summary)
    if not ask_keep or not dens_keep: raise SystemExit(1)

if __name__=="__main__":
    main()
