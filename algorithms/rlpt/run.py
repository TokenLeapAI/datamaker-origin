#!/usr/bin/env python3
"""RLPT: curate pretraining text into next-segment RL prompts."""
from __future__ import annotations
import argparse, json, logging, sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT=Path(__file__).resolve().parent
_ROOT=_PROJECT.parents[1]
sys.path.insert(0,str(_PROJECT)); sys.path.insert(0,str(_ROOT))
from lib.config import bind_run_output_dir, load_config
from lib.curate import is_harmful, jaccard, mask_pii, ngrams, sentences, tokens
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from common_lib.llm import make_client

logger=logging.getLogger(__name__)

def setup_logging(config):
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root=logging.getLogger(); root.handlers.clear(); root.setLevel(logging.DEBUG)
    c=logging.StreamHandler(); c.setLevel(logging.INFO); c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s","%H:%M:%S")); root.addHandler(c)
    f=logging.FileHandler(config.run_log,"w",encoding="utf-8"); f.setLevel(logging.DEBUG); f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s","%H:%M:%S")); root.addHandler(f)

def chat(client, **kw):
    prompt=kw['prompt']; name=kw['name']
    if kw.get('print_llm_io'): logger.info("=== %s PROMPT BEGIN ===\n%s\n=== %s PROMPT END ===", name.upper(), prompt, name.upper())
    extra_body={"reasoning":{"effort": str(kw['reasoning'])}} if kw.get('reasoning') else None
    kwargs={"model": kw['model'], "messages":[{"role":"user","content": prompt}], "temperature": kw['temperature'], "max_tokens": kw['max_tokens']}
    if extra_body: kwargs["extra_body"]=extra_body
    resp=client.chat.completions.create(**kwargs)
    raw=(resp.choices[0].message.content or "") if resp.choices else ""
    if kw.get('print_llm_io'): logger.info("=== %s RESPONSE BEGIN ===\n%s\n=== %s RESPONSE END ===", name.upper(), raw, name.upper())
    return raw

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config', required=True); ap.add_argument('--print-llm-io', action='store_true')
    args=ap.parse_args(); config=load_config(Path(args.config))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'); run_dir=config.output_dir/f'run-{stamp}'
    config=bind_run_output_dir(config, run_dir); setup_logging(config); client=make_client()

    logger.info('=== Stage 1: Load ===')
    docs=load_jsonl(config.documents); benches=load_jsonl(config.benchmarks)
    write_jsonl(run_dir/'loaded.jsonl', docs); logger.info('docs=%d', len(docs))

    logger.info('=== Stage 2: Near-dup ===')
    kept=[]; grams=[]
    for d in docs:
        g=ngrams(d['text'])
        if any(jaccard(g, prev)>=config.jaccard_threshold for prev in grams):
            logger.info('drop near-dup %s', d['id']); continue
        grams.append(g); kept.append(d)
    write_jsonl(run_dir/'dedup.jsonl', kept)

    logger.info('=== Stage 3: PII / harmful / decontam ===')
    cleaned=[]
    bench_grams=[ngrams(b['text']) for b in benches]
    for d in kept:
        text=mask_pii(d['text'])
        if is_harmful(text):
            logger.info('drop harmful %s', d['id']); continue
        g=ngrams(text)
        if any(jaccard(g, bg)>=0.5 or b['text'].lower() in text.lower() for b,bg in zip(benches, bench_grams)):
            logger.info('drop contaminated %s', d['id']); continue
        cleaned.append({**d, 'text': text})
    write_jsonl(run_dir/'cleaned.jsonl', cleaned)

    logger.info('=== Stage 4-5: Segment + prompts ===')
    prompts=[]
    dropped=[]
    for d in cleaned:
        sents=sentences(d['text'])
        for i in range(1, len(sents)):
            ctx=' '.join(sents[:i]); nxt=sents[i]
            nt=len(tokens(nxt)); ct=len(tokens(ctx))
            if nt < config.min_tokens or nt > config.max_tokens_seg or ct > config.max_context:
                dropped.append({'doc': d['id'], 'i': i, 'nt': nt, 'ct': ct}); continue
            prompts.append({
                'id': f"{d['id']}_{i}",
                'doc_id': d['id'],
                'context': ctx,
                'next_segment': nxt,
                'prompt': (
                    "Read the context and reason step by step. Then predict the next segment "
                    f"and wrap it in <next>...</next>.\n\nContext:\n{ctx}"
                ),
            })
    write_jsonl(run_dir/'dropped_segments.jsonl', dropped)
    write_jsonl(run_dir/'prompts.jsonl', prompts)
    logger.info('prompts=%d', len(prompts))

    logger.info('=== Stage 6: GRM stand-in on first prompt ===')
    grm=[]
    if prompts:
        p=prompts[0]
        raw=chat(client, prompt=fill(load_text_prompt(config.project_root,'grm'), context=p['context'], predicted=p['next_segment'], reference=p['next_segment']),
                 name='grm', model=config.model, temperature=config.temperature, max_tokens=config.max_tokens, reasoning=config.reasoning, print_llm_io=args.print_llm_io)
        grm.append({'id': p['id'], 'raw': raw})
    write_jsonl(run_dir/'grm.jsonl', grm)
    write_jsonl(run_dir/'final.jsonl', prompts)
    write_json(run_dir/'run_summary.json', {'docs': len(docs), 'dedup': len(kept), 'cleaned': len(cleaned), 'prompts': len(prompts)})
    logger.info('final=%d run_dir=%s', len(prompts), run_dir)
    return 0 if prompts else 1

if __name__=='__main__':
    raise SystemExit(main())
