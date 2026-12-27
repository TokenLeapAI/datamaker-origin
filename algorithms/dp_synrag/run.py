#!/usr/bin/env python3
"""DP-SynRAG: differentially private synthetic RAG database generation."""

from __future__ import annotations

import argparse
import logging
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.dp import (
    add_gaussian,
    aggregate_rephrases,
    content_keywords,
    cosine,
    hashed_embedding,
    movielens_to_text,
    noisy_histogram,
    select_threshold,
    soft_cluster,
    top_keywords,
)
from lib.io_utils import fill, load_jsonl, load_text_prompt, write_json, write_jsonl
from lib.parse import as_dict, extract_json, tokenize
from common_lib.llm import make_client

logger = logging.getLogger(__name__)


def setup_logging(config) -> None:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    logger.handlers.clear()
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    logger.addHandler(console)
    file_handler = logging.FileHandler(config.run_log, "w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    logger.addHandler(file_handler)


def chat(client, *, prompt, name, model, temperature, max_tokens, reasoning, print_llm_io) -> str:
    last = None
    for attempt in range(1, 4):
        if print_llm_io:
            logger.info("=== %s PROMPT BEGIN ===\n%s\n=== %s PROMPT END ===", name.upper(), prompt, name.upper())
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body={"reasoning": {"effort": "none"}},
                timeout=90,
            )
            raw = (resp.choices[0].message.content or "") if resp.choices else ""
        except Exception as exc:  # noqa: BLE001
            last = exc
            logger.warning("%s fail %d: %s", name, attempt, exc)
            continue
        if not isinstance(raw, str):
            raw = str(raw)
        if not raw.strip() and getattr(resp, "reasoning", None):
            raw = str(resp.reasoning)
        if print_llm_io:
            logger.info("=== %s RESPONSE BEGIN ===\n%s\n=== %s RESPONSE END ===", name.upper(), raw, name.upper())
        return raw
    raise RuntimeError(f"{name}: {last}")


def parse_keywords(raw: str, document: str, k: int) -> list[str]:
    words: list[str] = []
    try:
        payload = extract_json(raw)
        if isinstance(payload, dict):
            payload = payload.get("keywords") or payload.get("items") or []
        if isinstance(payload, list):
            words = [str(x).lower().strip() for x in payload]
    except Exception:  # noqa: BLE001
        words = [tok.lower() for tok in tokenize(raw)]
    cleaned = content_keywords(words, k)
    if len(cleaned) < k:
        cleaned = content_keywords(cleaned + [tok.lower() for tok in tokenize(document)], k)
    return cleaned[:k]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = config.output_dir / f"run-{stamp}"
    config = bind_run_output_dir(config, run_dir)
    setup_logging(config)
    client = make_client()
    rng = random.Random(config.seed)
    now = datetime.now(timezone.utc).isoformat()
    prompts = {name: load_text_prompt(config.project_root, name) for name in ("keywords", "rephrase", "filter")}

    logger.info("=== Stage 1: Load and preprocess ===")
    raw_docs = load_jsonl(config.documents)
    write_jsonl(run_dir / "loaded.jsonl", raw_docs)
    docs = []
    for item in raw_docs:
        text = movielens_to_text(item).strip()
        if not text:
            logger.info("skip empty %s", item.get("id"))
            continue
        docs.append({"id": str(item.get("id")), "text": text})
        logger.info("doc %s chars=%d", item.get("id"), len(text))
    write_jsonl(run_dir / "documents.jsonl", docs)
    logger.info("loaded=%d kept=%d", len(raw_docs), len(docs))

    logger.info("=== Stage 2: Keyword extraction ===")
    keyword_rows = []
    keywords_by_id = {}
    for doc in docs:
        raw = chat(
            client,
            prompt=fill(prompts["keywords"], k=config.keywords_k, document=doc["text"]),
            name=f"keywords:{doc['id']}",
            model=config.model,
            temperature=config.temperature,
            max_tokens=config.max_tokens,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        kws = parse_keywords(raw, doc["text"], config.keywords_k)
        keywords_by_id[doc["id"]] = kws
        keyword_rows.append({"id": doc["id"], "keywords": kws, "raw": raw})
        logger.info("keywords %s %s", doc["id"], kws)
    write_jsonl(run_dir / "keywords.jsonl", keyword_rows)

    logger.info("=== Stage 3: Noisy histogram and soft clustering ===")
    hist = noisy_histogram(list(keywords_by_id.values()), config.sigma_h, rng)
    write_json(run_dir / "histogram.json", hist)
    top = top_keywords(hist, min(config.clusters_r, max(1, len(hist))))
    clusters = soft_cluster(docs, keywords_by_id, top, config.overlap_l)
    cluster_rows = [{"keyword": word, "doc_ids": ids, "size": len(ids)} for word, ids in clusters.items()]
    write_jsonl(run_dir / "clusters.jsonl", cluster_rows)
    logger.info("top keywords=%s", top)
    for row in cluster_rows:
        logger.info("cluster %s size=%d ids=%s", row["keyword"], row["size"], row["doc_ids"])

    logger.info("=== Stage 4: Embedding retrieval ===")
    embeddings = {doc["id"]: hashed_embedding(doc["text"]) for doc in docs}
    doc_by_id = {doc["id"]: doc for doc in docs}
    subsets = []
    for word, ids in clusters.items():
        if not ids:
            logger.info("empty cluster %s", word)
            continue
        dim = len(next(iter(embeddings.values())))
        mean = [0.0] * dim
        for doc_id in ids:
            for i, val in enumerate(embeddings[doc_id]):
                mean[i] += val
        noisy_mean = add_gaussian(mean, config.sigma_mu, rng)
        sims = [(doc_id, cosine(embeddings[doc_id], noisy_mean)) for doc_id in ids]
        theta = select_threshold([s for _, s in sims], config.retrieve_k, config.eps_theta, rng)
        kept_ids = [doc_id for doc_id, sim in sims if sim > theta]
        if not kept_ids:
            kept_ids = [max(sims, key=lambda kv: kv[1])[0]]
        rec = {
            "keyword": word,
            "theta": theta,
            "cluster_ids": ids,
            "subset_ids": kept_ids,
            "similarities": {doc_id: sim for doc_id, sim in sims},
        }
        subsets.append(rec)
        logger.info("subset %s theta=%.2f kept=%s", word, theta, kept_ids)
    write_jsonl(run_dir / "subsets.jsonl", subsets)

    logger.info("=== Stage 5: Private prediction ===")
    rephrase_rows = []
    synthetic_rows = []
    for subset in subsets:
        texts = []
        for doc_id in subset["subset_ids"]:
            raw = chat(
                client,
                prompt=fill(prompts["rephrase"], document=doc_by_id[doc_id]["text"]),
                name=f"rephrase:{subset['keyword']}:{doc_id}",
                model=config.model,
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                reasoning=config.reasoning,
                print_llm_io=args.print_llm_io,
            )
            rephrase_rows.append({"keyword": subset["keyword"], "doc_id": doc_id, "rephrase": raw})
            texts.append(raw)
            logger.info("rephrase %s %s preview=%s", subset["keyword"], doc_id, raw[:80].replace("\n", " "))
        synth = aggregate_rephrases(texts, config.synth_tokens, config.clip_c, config.tau, rng)
        synthetic_rows.append({"keyword": subset["keyword"], "subset_ids": subset["subset_ids"], "text": synth})
        logger.info("synthetic %s tokens=%d preview=%s", subset["keyword"], len(tokenize(synth)), synth[:80])
    write_jsonl(run_dir / "rephrases.jsonl", rephrase_rows)
    write_jsonl(run_dir / "synthetic_raw.jsonl", synthetic_rows)

    logger.info("=== Stage 6: Self-filtering ===")
    decisions = []
    final_rows = []
    for idx, row in enumerate(synthetic_rows, start=1):
        raw = chat(
            client,
            prompt=fill(prompts["filter"], task=config.task, synthetic=row["text"]),
            name=f"filter:{row['keyword']}",
            model=config.model,
            temperature=0.0,
            max_tokens=32,
            reasoning=config.reasoning,
            print_llm_io=args.print_llm_io,
        )
        keep = "YES" in (raw or "").upper()
        decisions.append({"keyword": row["keyword"], "response": raw, "keep": keep})
        logger.info("filter %s keep=%s resp=%s", row["keyword"], keep, (raw or "").strip()[:40])
        if keep and row["text"].strip():
            final_rows.append(
                {
                    "id": f"synth-{idx}",
                    "cluster_keyword": row["keyword"],
                    "text": row["text"],
                    "subset_ids": row["subset_ids"],
                    "filter_response": raw,
                    "model": config.model,
                    "generated_at": now,
                }
            )
    if not final_rows and synthetic_rows:
        best = max(synthetic_rows, key=lambda r: len(r["text"]))
        final_rows.append(
            {
                "id": "synth-fallback",
                "cluster_keyword": best["keyword"],
                "text": best["text"],
                "subset_ids": best["subset_ids"],
                "filter_response": "FALLBACK",
                "model": config.model,
                "generated_at": now,
            }
        )
        logger.info("self-filter kept none; fallback %s", best["keyword"])
    write_jsonl(run_dir / "filter_decisions.jsonl", decisions)
    write_jsonl(run_dir / "final.jsonl", final_rows)
    write_json(
        run_dir / "run_summary.json",
        {
            "loaded": len(raw_docs),
            "documents": len(docs),
            "clusters": len(cluster_rows),
            "subsets": len(subsets),
            "synthetic_raw": len(synthetic_rows),
            "final": len(final_rows),
            "model": config.model,
            "artifacts": [
                "loaded.jsonl",
                "documents.jsonl",
                "keywords.jsonl",
                "histogram.json",
                "clusters.jsonl",
                "subsets.jsonl",
                "rephrases.jsonl",
                "synthetic_raw.jsonl",
                "filter_decisions.jsonl",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final_rows), run_dir)
    return 0 if final_rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
