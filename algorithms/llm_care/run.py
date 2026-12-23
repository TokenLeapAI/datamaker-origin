#!/usr/bin/env python3
"""LLM-CARe: Critic–Adviser–Reviser cyclic refinement for synthetic EMR corpus (quick run)."""
from __future__ import annotations
import argparse, json, logging, os, re, sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT))
from lib.config import CareConfig, bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, fill, load_json, load_text_prompt, write_json
from lib.parse import parse_adviser, parse_critic, parse_emr, parse_field_patch
from openai import OpenAI

logger = logging.getLogger(__name__)
_ATTEMPTS = 2
FIELDS = ["patient_info","chief_complaint","history_of_present_illness","hospital_course","discharge_diagnosis","discharge_instructions"]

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

def age_bin(age: int) -> str:
    lo=(age//10)*10
    return f"{lo}-{lo+9}"

def parse_sex_age(patient_info: str):
    low=patient_info.lower()
    sex=None
    if "female" in low or "woman" in low: sex="female"
    elif "male" in low or "man" in low: sex="male"
    m=re.search(r"(\\d{1,3})\\s*(?:-year|/|-)?\\s*(?:year|yo|y/o)?", low)
    age=int(m.group(1)) if m else None
    return sex, age

def corpus_feedback(emrs, ref):
    """Tiny demographic typicality stand-in: nudge sex/age toward ref targets."""
    feedbacks=[]
    sexes=[parse_sex_age(e["patient_info"])[0] for e in emrs]
    male=sum(1 for s in sexes if s=="male"); female=sum(1 for s in sexes if s=="female")
    n=len(emrs)
    want_male=round(n*ref["sex"]["male"])
    for i,e in enumerate(emrs):
        tips=[]
        sex,age=parse_sex_age(e["patient_info"])
        if sex is None:
            tips.append("Add sex male" if male < want_male else "Add sex female")
        elif sex=="male" and male>want_male and i==sexes.index("male"):
            tips.append("Please modify the gender to female"); male-=1
        if age is None:
            # pick a mid age from densest bin
            bin_name=max(ref["age_bins"], key=ref["age_bins"].get)
            lo=int(bin_name.split("-")[0]); tips.append(f"Please add the age {lo+2}")
        feedbacks.append("; ".join(tips) if tips else "")
    return feedbacks

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True); ap.add_argument("--print-llm-io",action="store_true")
    args=ap.parse_args()
    config=load_config(Path(args.config))
    stamp=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    config=bind_run_output_dir(config, config.output_dir/f"run-{stamp}")
    setup_logging(config)

    conditions=load_json(config.conditions)
    refs=load_json(config.ref_targets)
    criteria=load_json(config.criteria)[:config.max_criteria]
    condition=conditions[config.condition_id]
    ref=refs[config.condition_id]
    prompts={k: load_text_prompt(config.project_root, getattr(config,f"prompt_{k}")) for k in ("generator","critic","adviser","reviser","corpus_reviser")}
    client=make_client()

    drafts=[]
    for i in range(config.n_drafts):
        emr=chat(client, config=config, prompt=fill(prompts["generator"], condition=condition), prompt_name=f"generator_{i}",
                 model=config.model, temperature=config.temperature, max_tokens=config.max_tokens,
                 reasoning=config.reasoning, print_llm_io=args.print_llm_io, parse_fn=parse_emr)
        drafts.append(emr)
        append_jsonl(config.drafts_output, {"i": i, "stage":"draft", "emr": emr})
        logger.info("DRAFT %d patient_info=%s", i, emr["patient_info"][:80])

    # corpus-level demographic nudge (stand-in for full distribution critic)
    fb = corpus_feedback(drafts, ref)
    for i,(emr,tip) in enumerate(zip(drafts, fb)):
        if not tip: continue
        try:
            patched=chat(client, config=config, prompt=fill(prompts["corpus_reviser"], emr=json.dumps(emr,ensure_ascii=False), feedback=tip),
                         prompt_name=f"corpus_reviser_{i}", temperature=0.2,
                         max_tokens=config.max_tokens, print_llm_io=args.print_llm_io, parse_fn=parse_emr)
            drafts[i]=patched
            append_jsonl(config.drafts_output, {"i": i, "stage":"corpus_revised", "feedback": tip, "emr": patched})
            logger.info("CORPUS revise %d %s", i, tip)
        except Exception as exc:
            logger.warning("corpus revise fail %d: %s", i, exc)

    # section-level critic–adviser–reviser
    for i, emr in enumerate(drafts):
        for round_id in range(config.max_refine_rounds):
            for field, requirement in criteria:
                subset={field: emr[field]}
                try:
                    crit=chat(client, config=config, prompt=fill(prompts["critic"], field=field, emr=json.dumps(subset,ensure_ascii=False), requirement=requirement),
                              prompt_name=f"critic_{i}_{field}", temperature=0.0,
                              max_tokens=256, print_llm_io=args.print_llm_io, parse_fn=parse_critic)
                except Exception as exc:
                    logger.warning("critic fail: %s", exc); continue
                append_jsonl(config.critiques_output, {"i":i,"field":field,"requirement":requirement,"critic":crit})
                if crit["meets_requirement"]:
                    logger.info("OK i=%d %s", i, field); continue
                try:
                    adv=chat(client, config=config, prompt=fill(prompts["adviser"], field=field, emr=json.dumps(subset,ensure_ascii=False), requirement=requirement),
                             prompt_name=f"adviser_{i}_{field}", temperature=0.2,
                             max_tokens=400, print_llm_io=args.print_llm_io, parse_fn=parse_adviser)
                    mod_field=adv["field_to_modify"] if adv["field_to_modify"] in FIELDS else field
                    patch=chat(client, config=config, prompt=fill(prompts["reviser"], emr=json.dumps(emr,ensure_ascii=False), field=mod_field, feedback=adv["modification_suggestion"]).replace('"{field}"', f'"{mod_field}"'),
                               prompt_name=f"reviser_{i}_{mod_field}", temperature=0.2,
                               max_tokens=600, print_llm_io=args.print_llm_io,
                               parse_fn=lambda r, f=mod_field: parse_field_patch(r,f))
                    emr={**emr, **patch}
                    append_jsonl(config.critiques_output, {"i":i,"field":field,"adviser":adv,"patch":patch})
                    logger.info("REVISE i=%d %s -> %s", i, field, mod_field)
                except Exception as exc:
                    logger.warning("refine fail i=%d %s: %s", i, field, exc)
        drafts[i]=emr
        append_jsonl(config.kept_output, {"i": i, "condition_id": config.condition_id, "condition": condition, "emr": emr})
        logger.info("KEEP %d", i)

    write_json(config.run_dir/"run_summary.json", {"condition_id": config.condition_id, "n": len(drafts), "criteria": criteria})
    logger.info("done kept=%d", len(drafts))
    if not drafts: raise SystemExit(1)

if __name__=="__main__":
    main()
