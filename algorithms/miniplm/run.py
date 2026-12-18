#!/usr/bin/env python3
"""MiniPLM difference sampling for pre-training corpus refinement (quick run)."""
from __future__ import annotations

import argparse
import logging
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT))

from openai import OpenAI

from lib.config import Config, bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.ref_lm import fit_unigram, mean_logprob, quality_to_logp
from lib.select import difference_select, parse_teacher_score

logger = logging.getLogger(__name__)
_ATTEMPTS = 2


def setup_logging(config: Config) -> None:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)
    c = logging.StreamHandler()
    c.setLevel(logging.INFO)
    c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(c)
    f = logging.FileHandler(config.run_log, "w", encoding="utf-8")
    f.setLevel(logging.DEBUG)
    f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(f)


DEFAULT_OPENAI_BASE_URL = "https://openrouter.ai/api/v1"


def _resolve_api_key() -> str:
    v = os.environ.get("OPENAI_API_KEY", "").strip()
    if not v:
        raise RuntimeError("Set OPENAI_API_KEY before running.")
    return v


def make_client() -> OpenAI:
    return OpenAI(
        api_key=_resolve_api_key(),
        base_url=os.environ.get("OPENAI_BASE_URL", "").strip() or DEFAULT_OPENAI_BASE_URL,
    )


def log_io(kind: str, name: str, text: str, enabled: bool) -> None:
    if enabled:
        logger.info("=== %s %s BEGIN ===\n%s\n=== %s %s END ===", name.upper(), kind, text, name.upper(), kind)


def teacher_score(
    client: OpenAI,
    *,
    prompt: str,
    prompt_name: str,
    model: str,
    temperature: float,
    max_tokens: int,
    reasoning: str,
    print_llm_io: bool,
) -> tuple[float | None, str]:
    last: Exception | None = None
    for attempt in range(1, _ATTEMPTS + 1):
        log_io("PROMPT", prompt_name, prompt, print_llm_io)
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            raw = (resp.choices[0].message.content or "") if resp.choices else ""
        except Exception as exc:  # noqa: BLE001
            last = exc
            logger.warning("%s fail %d: %s", prompt_name, attempt, exc)
            continue
        if not isinstance(raw, str):
            raw = str(raw)
        log_io("RESPONSE", prompt_name, raw, print_llm_io)
        score = parse_teacher_score(raw)
        if score is not None:
            return score, raw
        logger.warning("%s parse fail attempt %d raw=%r", prompt_name, attempt, raw[:200])
    if last:
        logger.warning("%s gave up after errors: %s", prompt_name, last)
    return None, ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--print-llm-io", action="store_true")
    args = ap.parse_args()

    config = load_config(Path(args.config))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    config = bind_run_output_dir(config, run_dir)
    setup_logging(config)

    # === Stage 1: Load ===
    logger.info("=== Stage 1: Load corpus ===")
    docs = load_jsonl(config.documents)
    write_jsonl(config.loaded_output, docs)
    logger.info("loaded docs=%d path=%s", len(docs), config.documents)

    # === Stage 2: D_ref ===
    logger.info("=== Stage 2: Reference subset ===")
    rng = random.Random(config.seed)
    n_ref = max(1, int(len(docs) * config.ref_fraction))
    n_ref = min(n_ref, max(1, len(docs) - 1)) if len(docs) > 1 else 1
    ref_ids = set(rng.sample([d["id"] for d in docs], n_ref))
    d_ref = [d for d in docs if d["id"] in ref_ids]
    write_jsonl(config.d_ref_output, d_ref)
    logger.info("D_ref size=%d ids=%s", len(d_ref), sorted(ref_ids))

    # === Stage 3: Fit ref LM ===
    logger.info("=== Stage 3: Fit reference unigram ===")
    priors = fit_unigram([d.get("text", "") for d in d_ref])
    write_json(run_dir / "ref_priors.json", {
        "vocab_size": len(priors),
        "top": sorted(
            ((k, v) for k, v in priors.items() if k != "__unk__"),
            key=lambda kv: -kv[1],
        )[:40],
    })
    logger.info("ref unigram vocab=%d", len(priors))

    # === Stage 4: Score ===
    logger.info("=== Stage 4: Teacher + ref scoring ===")
    prompt_t = load_text_prompt(config.project_root, config.prompt_teacher)
    client = make_client()
    scored: list[dict] = []
    for d in docs:
        text = d.get("text", "")
        log_p_ref = mean_logprob(text, priors)
        in_ref = d["id"] in ref_ids
        q_score, raw = teacher_score(
            client,
            prompt=fill(prompt_t, text=text),
            prompt_name=f"teacher_{d['id']}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        if q_score is None:
            log_p_teacher = None
            reward = None
            logger.warning("score FAIL %s — mark filtered", d["id"])
        else:
            log_p_teacher = quality_to_logp(q_score)
            # paper: r = log p - log p_ref; upstream: NLL_ref - NLL_teacher
            reward = log_p_teacher - log_p_ref
        row = {
            "id": d["id"],
            "text": text,
            "in_d_ref": in_ref,
            "teacher_quality": q_score,
            "log_p_teacher": log_p_teacher,
            "log_p_ref": log_p_ref,
            "reward": reward,
            "raw_teacher": raw[:500] if raw else None,
        }
        scored.append(row)
        append_jsonl(config.scores_output, row)
        logger.info(
            "score %s in_ref=%s quality=%s log_p_t=%s log_p_ref=%.4f reward=%s",
            d["id"],
            in_ref,
            q_score,
            f"{log_p_teacher:.4f}" if log_p_teacher is not None else None,
            log_p_ref,
            f"{reward:.4f}" if reward is not None else None,
        )

    # === Stage 5: Difference sampling ===
    logger.info("=== Stage 5: Difference sampling ===")
    kept, filtered = difference_select(scored, sampling_ratio=config.sampling_ratio)
    for r in kept:
        append_jsonl(config.kept_output, r)
        logger.info("KEEP %s reward=%.4f", r["id"], r["reward"])
    for r in filtered:
        append_jsonl(config.filtered_output, r)
        logger.info("FILTER %s decision=%s reward=%s", r["id"], r.get("decision"), r.get("reward"))

    # === Stage 6: Summary ===
    logger.info("=== Stage 6: Summary ===")
    summary = {
        "docs": len(docs),
        "d_ref": len(d_ref),
        "scored": len(scored),
        "kept": len(kept),
        "filtered": len(filtered),
        "sampling_ratio": config.sampling_ratio,
        "ref_fraction": config.ref_fraction,
        "model": config.model,
        "artifacts": {
            "loaded": config.loaded_output.name,
            "d_ref": config.d_ref_output.name,
            "ref_priors": "ref_priors.json",
            "scores": config.scores_output.name,
            "kept": config.kept_output.name,
            "filtered": config.filtered_output.name,
            "run_log": config.run_log.name,
        },
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("done kept=%d filtered=%d run_dir=%s", len(kept), len(filtered), run_dir)
    if not kept:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
