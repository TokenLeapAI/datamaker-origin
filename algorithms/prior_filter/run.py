#!/usr/bin/env python3
"""Prior-based noisy text filtering (quick run; no LLM / no GPT-2 download)."""
from __future__ import annotations
import argparse, logging, math, random, sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJECT))
from lib.config import PriorFilterConfig, bind_run_output_dir, load_config
from lib.io_utils import append_jsonl, load_jsonl, write_json
from lib.prior import estimate_priors, score_document, select_by_median_band, median
from lib.tokenize import tokenize

logger = logging.getLogger(__name__)

def setup_logging(config: PriorFilterConfig):
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger(); root.handlers.clear(); root.setLevel(logging.DEBUG)
    c = logging.StreamHandler(); c.setLevel(logging.INFO)
    c.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(c)
    f = logging.FileHandler(config.run_log, "w", encoding="utf-8"); f.setLevel(logging.DEBUG)
    f.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(f)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--print-llm-io", action="store_true", help="No-op here (pipeline is LLM-free); kept for CLI parity.")
    args = ap.parse_args()

    config = load_config(Path(args.config))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    config = bind_run_output_dir(config, run_dir)
    setup_logging(config)

    docs = load_jsonl(config.documents)
    logger.info("loaded docs=%d retain_ratio=%.2f prior_mode=%s tokenizer=%s",
                len(docs), config.retain_ratio, config.prior_mode, config.tokenizer)

    # optional subsample for prior estimation (paper b)
    rng = random.Random(0)
    prior_docs = docs
    if 0 < config.subsample_ratio < 1.0:
        k = max(1, int(len(docs) * config.subsample_ratio))
        prior_docs = rng.sample(docs, k)
        logger.info("prior subsample=%d / %d", len(prior_docs), len(docs))

    tokenized_all = []
    for d in docs:
        toks = tokenize(d.get("text", ""), config.tokenizer)
        tokenized_all.append(toks)
    tokenized_prior = [tokenize(d.get("text", ""), config.tokenizer) for d in prior_docs]
    prior = estimate_priors(tokenized_prior, mode=config.prior_mode)
    write_json(run_dir / "token_priors.json", {"mode": config.prior_mode, "vocab_size": len(prior),
                                               "top": sorted(prior.items(), key=lambda kv: -kv[1])[:50]})
    logger.info("estimated priors vocab=%d", len(prior))

    scores = []
    for d, toks in zip(docs, tokenized_all):
        sc = score_document(d["id"], toks, prior)
        scores.append(sc)
        append_jsonl(config.scores_output, {
            "doc_id": sc.doc_id, "n_tokens": sc.n_tokens, "mu": sc.mu, "sigma": sc.sigma,
            "too_short": sc.n_tokens < config.min_tokens,
        })
        logger.info("score %s n=%d mu=%.4f sigma=%.6f", sc.doc_id, sc.n_tokens, sc.mu if sc.n_tokens else float("nan"), sc.sigma if sc.n_tokens else float("nan"))

    # exclude too-short from selection pool but mark filtered
    eligible_idx = [i for i, sc in enumerate(scores) if sc.n_tokens >= config.min_tokens and not math.isnan(sc.mu)]
    means = [scores[i].mu for i in eligible_idx]
    stds = [scores[i].sigma for i in eligible_idx]
    mask_el = select_by_median_band(means, stds, config.retain_ratio) if eligible_idx else []
    keep = {eligible_idx[j] for j, m in enumerate(mask_el) if m}

    m_mu = median(means) if means else float("nan")
    m_sg = median(stds) if stds else float("nan")
    logger.info("corpus median mu=%.4f sigma=%.6f eligible=%d keep=%d", m_mu, m_sg, len(eligible_idx), len(keep))

    kept_n = filtered_n = 0
    for i, d in enumerate(docs):
        sc = scores[i]
        decision = "keep" if i in keep else "filter"
        row = {
            "id": d["id"], "text": d.get("text", ""),
            "mu": sc.mu, "sigma": sc.sigma, "n_tokens": sc.n_tokens,
            "delta_mu": abs(sc.mu - m_mu) if sc.n_tokens >= config.min_tokens else None,
            "delta_sigma": abs(sc.sigma - m_sg) if sc.n_tokens >= config.min_tokens else None,
            "decision": decision,
        }
        if decision == "keep":
            append_jsonl(config.kept_output, row); kept_n += 1
            logger.info("KEEP %s", d["id"])
        else:
            append_jsonl(config.filtered_output, row); filtered_n += 1
            logger.info("FILTER %s", d["id"])

    summary = {
        "docs": len(docs), "kept": kept_n, "filtered": filtered_n,
        "retain_ratio_target": config.retain_ratio,
        "prior_mode": config.prior_mode, "tokenizer": config.tokenizer,
        "median_mu": m_mu, "median_sigma": m_sg,
        "artifacts": {
            "scores": str(config.scores_output.name),
            "kept": str(config.kept_output.name),
            "filtered": str(config.filtered_output.name),
            "token_priors": "token_priors.json",
        },
    }
    write_json(run_dir / "run_summary.json", summary)
    logger.info("done kept=%d filtered=%d run_dir=%s", kept_n, filtered_n, run_dir)
    if kept_n == 0:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
