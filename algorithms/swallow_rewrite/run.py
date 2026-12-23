#!/usr/bin/env python3
"""SwallowCode/SwallowMath rewrite pipeline (quick run): filter → SGCR → SCOR + math rewrite."""
from __future__ import annotations
import argparse, logging, os, sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT=Path(__file__).resolve().parent
from openai import OpenAI

sys.path.insert(0,str(_PROJECT))
from lib.config import Config, bind_run_output_dir, load_config
from lib.filters import heuristic_style_score, is_contaminated, syntax_ok
from lib.io_utils import append_jsonl, fill, load_jsonl, load_text_prompt, write_json
from lib.parse import extract_python_block, parse_sgcr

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

def chat(client,*,config,prompt,prompt_name,temperature,max_tokens,print_llm_io,parse_fn,**_ignored):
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
        try: return parse_fn(raw)
        except Exception as exc:
            last=exc; logger.warning("%s parse fail %d: %s",prompt_name,attempt,exc)
    raise RuntimeError(f"{prompt_name}: {last}")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--print-llm-io",action="store_true")
    args=ap.parse_args()
    config=load_config(Path(args.config))
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    config=bind_run_output_dir(config, config.output_dir/f"run-{stamp}")
    setup_logging(config)

    code_docs=load_jsonl(config.code_docs)[:config.max_code]
    math_docs=load_jsonl(config.math_docs)[:config.max_math]
    refs=load_jsonl(config.decontam_refs)
    prompts={
        "sgcr": load_text_prompt(config.project_root, config.prompt_sgcr),
        "scor": load_text_prompt(config.project_root, config.prompt_scor),
        "math": load_text_prompt(config.project_root, config.prompt_math),
    }
    client=make_client()
    kept=0; filtered=0

    for d in code_docs:
        code=d["text"]
        if not syntax_ok(code):
            append_jsonl(config.filtered_output, {"id": d["id"], "reason": "syntax"}); filtered+=1
            logger.info("FILTER syntax %s", d["id"]); continue
        score=heuristic_style_score(code)
        if score < config.min_pylint_score:
            # transform-and-retain: still rewrite instead of hard discard when slightly low; only drop empty
            logger.info("LOW-SCORE %s score=%.1f (still rewriting)", d["id"], score)
        try:
            sgcr=chat(client, config=config, prompt=fill(prompts["sgcr"], code=code), prompt_name=f"sgcr_{d['id']}",
                      model=config.model, temperature=config.temperature, max_tokens=config.max_tokens,
                      reasoning=config.reasoning, print_llm_io=args.print_llm_io, parse_fn=parse_sgcr)
        except Exception as exc:
            append_jsonl(config.filtered_output, {"id": d["id"], "reason": f"sgcr_fail:{exc}"}); filtered+=1
            logger.warning("SGCR fail %s: %s", d["id"], exc); continue
        append_jsonl(config.sgcr_output, {"id": d["id"], **sgcr})
        try:
            scor_code=chat(client, config=config, prompt=fill(prompts["scor"], code=sgcr["improved_code"]), prompt_name=f"scor_{d['id']}",
                           model=config.model, temperature=config.temperature, max_tokens=config.max_tokens,
                           reasoning=config.reasoning, print_llm_io=args.print_llm_io, parse_fn=extract_python_block)
        except Exception as exc:
            append_jsonl(config.filtered_output, {"id": d["id"], "reason": f"scor_fail:{exc}"}); filtered+=1
            logger.warning("SCOR fail %s: %s", d["id"], exc); continue
        if not scor_code or not syntax_ok(scor_code):
            append_jsonl(config.filtered_output, {"id": d["id"], "reason": "scor_syntax"}); filtered+=1
            logger.info("FILTER scor_syntax %s", d["id"]); continue
        if is_contaminated(scor_code, refs, config.decontam_jaccard):
            append_jsonl(config.filtered_output, {"id": d["id"], "reason": "decontam"}); filtered+=1
            logger.info("FILTER decontam %s", d["id"]); continue
        append_jsonl(config.scor_output, {"id": d["id"], "code": scor_code})
        append_jsonl(config.kept_output, {"id": d["id"], "domain": "code", "text": scor_code})
        kept+=1; logger.info("KEEP code %s", d["id"])

    for d in math_docs:
        try:
            rewritten=chat(client, config=config, prompt=fill(prompts["math"], document=d["text"]), prompt_name=f"math_{d['id']}",
                           model=config.model, temperature=config.temperature, max_tokens=config.max_tokens,
                           reasoning=config.reasoning, print_llm_io=args.print_llm_io, parse_fn=lambda r: (r or '').strip())
        except Exception as exc:
            append_jsonl(config.filtered_output, {"id": d["id"], "reason": f"math_fail:{exc}"}); filtered+=1
            logger.warning("MATH fail %s: %s", d["id"], exc); continue
        if not rewritten:
            append_jsonl(config.filtered_output, {"id": d["id"], "reason": "empty"}); filtered+=1; continue
        if is_contaminated(rewritten, refs, config.decontam_jaccard):
            append_jsonl(config.filtered_output, {"id": d["id"], "reason": "decontam"}); filtered+=1
            logger.info("FILTER decontam math %s", d["id"]); continue
        append_jsonl(config.math_output, {"id": d["id"], "text": rewritten})
        append_jsonl(config.kept_output, {"id": d["id"], "domain": "math", "text": rewritten})
        kept+=1; logger.info("KEEP math %s", d["id"])

    summary={"kept": kept, "filtered": filtered, "code_in": len(code_docs), "math_in": len(math_docs)}
    write_json(config.run_dir/"run_summary.json", summary)
    logger.info("done %s", summary)
    if kept==0: raise SystemExit(1)

if __name__=="__main__":
    main()
