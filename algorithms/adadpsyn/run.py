#!/usr/bin/env python3
"""AdaDPSyn-style DP synthetic few-shot demos (quick run)."""
from __future__ import annotations
import argparse, json, logging, os, random, re, sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
_PROJECT=Path(__file__).resolve().parent
sys.path.insert(0,str(_PROJECT))
from lib.config import Config, bind_run_output_dir, load_config
from lib.dp import iterative_radius, noisy_mean
from lib.io_utils import append_jsonl, fill, load_jsonl, load_text_prompt, write_json, write_jsonl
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

def extract_json(raw):
    m=re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    text=m.group(1).strip() if m else raw.strip()
    try: return json.loads(text)
    except Exception:
        m=re.search(r"\{[\s\S]*\}", text)
        if not m: return None
        try: return json.loads(m.group(0))
        except Exception: return None

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--print-llm-io",action="store_true")
    args=ap.parse_args(); config=load_config(Path(args.config))
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir=config.output_dir/f"run-{stamp}"; config=bind_run_output_dir(config,run_dir); setup_logging(config)
    rng=random.Random(config.seed); docs=load_jsonl(config.documents); write_jsonl(run_dir/"private.jsonl", docs)
    labels=sorted({d["label"] for d in docs})
    # map labels to 1d scores for radius stand-in
    lab_idx={l:i for i,l in enumerate(labels)}
    logger.info("=== Stage 1: Subset votes + noisy mean + radius ===")
    subset_means=[]
    for s in range(config.n_subsets):
        subset=rng.sample(docs, min(config.subset_size, len(docs)))
        vals=[float(lab_idx[d["label"]]) for d in subset]
        subset_means.append(sum(vals)/len(vals))
        append_jsonl(run_dir/"subsets.jsonl", {"subset":s,"ids":[d["id"] for d in subset],"mean":subset_means[-1]})
    center=noisy_mean(subset_means, rng, config.noise_sigma)
    R, covered=iterative_radius(center, subset_means)
    write_json(run_dir/"dp_stats.json", {"center":center,"radius":R,"covered":covered,"labels":labels})
    logger.info("noisy center=%.3f R=%.3f covered=%d/%d", center, R, len(covered), len(subset_means))
    # pick label closest to noisy center
    target_label=min(labels, key=lambda l: abs(lab_idx[l]-center))
    logger.info("=== Stage 2: Synthesize demos for label=%s ===", target_label)
    client=make_client(); prompt_t=load_text_prompt(config.project_root,"synth_example")
    exemplars="\n".join(f"- [{d['label']}] {d['text']}" for d in docs if d["label"]==target_label) or "\n".join(f"- [{d['label']}] {d['text']}" for d in docs[:3])
    kept=[]
    for i in range(config.n_synthetic):
        raw=chat(client,prompt=fill(prompt_t,label=target_label,exemplars=exemplars),name=f"syn_{i}",
                 model=config.model,temperature=config.temperature,max_tokens=config.max_tokens,reasoning=config.reasoning,print_llm_io=args.print_llm_io)
        obj=extract_json(raw) or {"text":raw.strip().splitlines()[0][:200], "label":target_label}
        row={"id":f"s{i+1}","text":obj.get("text",""),"label":obj.get("label",target_label)}
        kept.append(row); append_jsonl(run_dir/"kept.jsonl", row); logger.info("SYNTH %s label=%s", row["id"], row["label"])
    # also emit ICL prompt blob
    icl="\n".join(f"Text: {r['text']}\nLabel: {r['label']}" for r in kept)
    (run_dir/"icl_prompt.txt").write_text(icl+"\n", encoding="utf-8")
    write_json(run_dir/"run_summary.json", {"private":len(docs),"synthetic":len(kept),"target_label":target_label,"noise_sigma":config.noise_sigma})
    logger.info("done synthetic=%d run_dir=%s", len(kept), run_dir)
    if not kept: raise SystemExit(1)
if __name__=="__main__": main()
