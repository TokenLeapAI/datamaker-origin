#!/usr/bin/env python3
"""SBP: nearest-neighbor pairing + conditional document synthesis (quick run)."""
from __future__ import annotations
import argparse, logging, os, re, sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

_PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT_DIR))

from lib.config import SbpConfig, bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, fill_prompt_template, load_documents, load_text_prompt
from lib.parse import parse_judge, parse_synth
from lib.similarity import jaccard, nearest_pairs

logger = logging.getLogger(__name__)
_THINK = re.compile(r"(?is)<(?:think|thinking|reasoning)>.*?</(?:think|thinking|reasoning)>")
_ATTEMPTS = 2

@dataclass
class Stats:
    pairs: int = 0
    synthesized: int = 0
    kept: int = 0
    rejected: int = 0
    generation_failures: int = 0

def setup_logging(config: SbpConfig) -> None:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger(); root.handlers.clear(); root.setLevel(logging.DEBUG)
    c=logging.StreamHandler(); c.setLevel(logging.INFO); c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")); root.addHandler(c)
    f=logging.FileHandler(config.run_log, mode="w", encoding="utf-8"); f.setLevel(logging.DEBUG); f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")); root.addHandler(f)

DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
OPENAI_REASONING_EFFORTS = frozenset({"low", "medium", "high", "minimal", "none"})

def _resolve_api_key() -> str:
    value = os.environ.get("OPENAI_API_KEY", "").strip()
    if value: return value
    raise RuntimeError("Set OPENAI_API_KEY before running.")

def _resolve_base_url() -> str:
    return os.environ.get("OPENAI_BASE_URL", "").strip() or DEFAULT_OPENAI_BASE_URL

def make_client() -> OpenAI:
    return OpenAI(api_key=_resolve_api_key(), base_url=_resolve_base_url())

def normalize_openrouter_reasoning(reasoning: Any):
    if reasoning is None: return None
    if isinstance(reasoning, bool): return {"enabled": True} if reasoning else {"effort": "none"}
    if isinstance(reasoning, int): return {"max_tokens": reasoning}
    if isinstance(reasoning, str): return {"effort": reasoning}
    if isinstance(reasoning, dict): return reasoning
    raise TypeError("bad reasoning")


def log_llm_io(kind, name, text, *, enabled):
    if enabled:
        logger.info("=== %s %s BEGIN ===\n%s\n=== %s %s END ===", name.upper(), kind, text, name.upper(), kind)

def strip_think(text: str) -> str:
    return _THINK.sub("", text).strip()

def chat_with_retry(client, *, config, prompt, prompt_name, temperature, max_tokens, print_llm_io, parse_fn):
    last=None
    for attempt in range(1, _ATTEMPTS+1):
        log_llm_io("PROMPT", prompt_name, prompt, enabled=print_llm_io)
        try:
            kwargs={"model": config.model, "messages":[{"role":"user","content":prompt}], "temperature": temperature, "max_tokens": max_tokens}
            base=str(getattr(client,"base_url","") or "")
            if "openrouter.ai" in base.lower():
                rp=normalize_openrouter_reasoning(config.reasoning)
                if rp is not None: kwargs["extra_body"]={"reasoning": rp}
            response=client.chat.completions.create(**kwargs)
            raw=""
            if response.choices:
                message=response.choices[0].message
                raw=(message.content if message is not None else None) or ""
            if not isinstance(raw,str): raw=str(raw)
        except Exception as exc:
            last=exc; logger.warning("%s fail %d: %s", prompt_name, attempt, exc); continue
        text=strip_think(raw)
        log_llm_io("RESPONSE", prompt_name, text, enabled=print_llm_io)
        try:
            return parse_fn(text)
        except Exception as exc:
            last=exc; logger.warning("%s parse fail %d: %s", prompt_name, attempt, exc)
    raise last

def run_pipeline(config: SbpConfig, *, print_llm_io: bool=False) -> int:
    setup_logging(config)
    docs=load_documents(config.documents)
    logger.info("loaded docs=%d", len(docs))
    pairs=nearest_pairs(docs, config.similarity_threshold, config.max_pairs)
    logger.info("nn pairs=%d threshold=%.3f", len(pairs), config.similarity_threshold)
    if not pairs:
        logger.error("no pairs"); return 1
    for a,b,score in pairs:
        append_jsonl(config.pairs_output, {"doc1_id": docs[a]["id"], "doc2_id": docs[b]["id"], "similarity": score})
    prompts={"synthesize": load_text_prompt(config.prompt_synthesize_path), "judge": load_text_prompt(config.prompt_judge_path)}
    client=make_client(); stats=Stats(pairs=len(pairs))
    for a,b,score in pairs:
        seed, neighbor = docs[a], docs[b]
        for k in range(config.syntheses_per_pair):
            try:
                synth=chat_with_retry(client, config=config, prompt=fill_prompt_template(prompts["synthesize"], seed_document=seed["text"], neighbor_document=neighbor["text"]), prompt_name="synthesize", temperature=config.synth_temperature, max_tokens=config.synth_max_tokens, print_llm_io=print_llm_io, parse_fn=parse_synth)
            except Exception as exc:
                stats.generation_failures += 1
                append_jsonl(config.rejected_output, {"stage":"synthesize","seed_id":seed["id"],"error":str(exc)})
                continue
            stats.synthesized += 1
            if jaccard(synth["text"], seed["text"]) >= config.repetition_jaccard or jaccard(synth["text"], neighbor["text"]) >= config.repetition_jaccard:
                stats.rejected += 1
                append_jsonl(config.rejected_output, {"stage":"repetition","seed_id":seed["id"],"text":synth["text"]})
                logger.info("reject repetition seed=%s", seed["id"]); continue
            try:
                judge=chat_with_retry(client, config=config, prompt=fill_prompt_template(prompts["judge"], seed_document=seed["text"], synthetic_document=synth["text"]), prompt_name="judge", temperature=config.judge_temperature, max_tokens=config.judge_max_tokens, print_llm_io=print_llm_io, parse_fn=parse_judge)
            except Exception as exc:
                stats.generation_failures += 1
                append_jsonl(config.rejected_output, {"stage":"judge","seed_id":seed["id"],"error":str(exc)}); continue
            if not (judge["relevant"] and judge["factual_ok"]):
                stats.rejected += 1
                append_jsonl(config.rejected_output, {"stage":"judge","seed_id":seed["id"],"judge":judge,"text":synth["text"]})
                logger.info("reject judge seed=%s %s", seed["id"], judge); continue
            append_jsonl(config.synthetic_output, {
                "id": f"{seed['id']}__synth{k}",
                "seed_id": seed["id"],
                "neighbor_id": neighbor["id"],
                "similarity": score,
                "title": synth["title"],
                "core_concept": synth["core_concept"],
                "text": synth["text"],
                "model": config.model,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            })
            stats.kept += 1
            logger.info("KEEP seed=%s concept=%s", seed["id"], synth["core_concept"][:80])
    logger.info("done pairs=%d synth=%d kept=%d rejected=%d fail=%d", stats.pairs, stats.synthesized, stats.kept, stats.rejected, stats.generation_failures)
    return 0 if stats.kept else 1

def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("--config", type=Path, required=True); ap.add_argument("--print-llm-io", action="store_true")
    args=ap.parse_args()
    try:
        cfg=bind_run_output_dir(load_config(args.config.resolve()))
        return run_pipeline(cfg, print_llm_io=args.print_llm_io)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr); return 1

if __name__ == "__main__":
    raise SystemExit(main())
