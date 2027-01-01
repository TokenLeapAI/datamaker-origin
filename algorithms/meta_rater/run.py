#!/usr/bin/env python3
"""Meta-rater: multi-dimensional pretraining data selection (minimal quick run)."""

from __future__ import annotations

import argparse
import logging
import math
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

_PROJECT = Path(__file__).resolve().parent
_ROOT = _PROJECT.parents[1]
sys.path.insert(0, str(_PROJECT))
sys.path.insert(0, str(_ROOT))

from lib.config import bind_run_output_dir, load_config
from lib.io_utils import load_jsonl, load_prompt, write_json, write_jsonl
from lib.parse import parse_score
from common_lib.llm import make_client

logger = logging.getLogger(__name__)
FEATURES = [
    "professionalism",
    "readability",
    "reasoning",
    "cleanliness",
    "unigram_entropy",
    "frac_no_alph_words",
    "uppercase_frac",
    "mean_word_length",
    "frac_chars_top_2gram",
    "word_count",
    "frac_chars_top_3gram",
    "num_sentences",
    "numerical_chars_frac",
    "unique_word_frac",
    "terminal_punct_frac",
    "wiki_overlap",
    "math_overlap",
    "books_overlap",
    "ad_score",
    "fluency_score",
    "fineweb_edu",
]
WIKI = {"photosynthesis", "oxygen", "attention", "gradient", "language", "model", "energy", "plants", "wikipedia"}
MATH = {"gradient", "parameter", "loss", "rate", "descent", "matrix", "equation", "theorem", "probability"}
BOOKS = {"once", "upon", "time", "story", "fox", "river", "moon", "home", "chapter", "said"}


def setup_logging(config) -> None:
    config.run_log.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(console)
    config.run_log.write_text("", encoding="utf-8")
    file_handler = logging.FileHandler(config.run_log, "a", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    root.addHandler(file_handler)


def chat(client, prompt, model, temperature, max_tokens, reasoning, print_llm_io, name):
    last = None
    for attempt in range(3):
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
        if print_llm_io:
            print(f"=== LLM {name} prompt ===\n{prompt}\n=== LLM {name} response ===\n{raw}\n")
            logger.debug("LLM %s prompt:\n%s", name, prompt)
            logger.debug("LLM %s response:\n%s", name, raw)
        return raw
    raise RuntimeError(f"{name} failed: {last}")


def words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z]+", text.lower())


def _ngram_frac(text: str, n: int) -> float:
    chars = list(text)
    if len(chars) < n:
        return 0.0
    counts: dict[str, int] = {}
    for i in range(len(chars) - n + 1):
        gram = "".join(chars[i : i + n])
        counts[gram] = counts.get(gram, 0) + 1
    top = max(counts.values()) if counts else 0
    return top / max(1, len(chars) - n + 1)


def rule_features(text: str) -> dict:
    toks = words(text)
    raw_toks = text.split()
    unique = len(set(toks)) / max(1, len(toks))
    wiki = len(set(toks) & WIKI) / max(1, len(WIKI))
    math_hit = len(set(toks) & MATH) / max(1, len(MATH))
    books_hit = len(set(toks) & BOOKS) / max(1, len(BOOKS))
    spam = sum(text.lower().count(term) for term in ("buy now", "click here", "!!!", "http://", "$$$"))
    ad_score = max(0.0, 5.0 - spam)
    counts: dict[str, int] = {}
    for tok in toks:
        counts[tok] = counts.get(tok, 0) + 1
    entropy = 0.0
    total = max(1, len(toks))
    for count in counts.values():
        p = count / total
        entropy -= p * math.log(p + 1e-12)
    no_alph = sum(1 for tok in raw_toks if not re.search(r"[A-Za-z]", tok)) / max(1, len(raw_toks))
    letters = [ch for ch in text if ch.isalpha()]
    upper = sum(1 for ch in letters if ch.isupper()) / max(1, len(letters))
    mean_len = (sum(len(tok) for tok in toks) / max(1, len(toks))) if toks else 0.0
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    lines = [ln for ln in text.splitlines() if ln.strip()] or [text]
    terminal = sum(1 for ln in lines if ln.rstrip()[-1:] in ".!?") / max(1, len(lines))
    digits = sum(ch.isdigit() for ch in text) / max(1, len(text))
    fluency = 5.0 if sentences and unique > 0.3 and spam == 0 else max(0.0, 5.0 - spam)
    return {
        "unigram_entropy": entropy,
        "frac_no_alph_words": no_alph * 5.0,
        "uppercase_frac": upper * 5.0,
        "mean_word_length": mean_len,
        "frac_chars_top_2gram": _ngram_frac(text, 2) * 5.0,
        "word_count": float(len(toks)),
        "frac_chars_top_3gram": _ngram_frac(text, 3) * 5.0,
        "num_sentences": float(len(sentences)),
        "numerical_chars_frac": digits * 5.0,
        "unique_word_frac": unique * 5.0,
        "terminal_punct_frac": terminal * 5.0,
        "wiki_overlap": wiki * 5.0,
        "math_overlap": math_hit * 5.0,
        "books_overlap": books_hit * 5.0,
        "ad_score": ad_score,
        "fluency_score": fluency,
    }


def dirichlet(n: int, dim: int, rng: random.Random) -> list[list[float]]:
    rows = []
    for _ in range(n):
        raw = [rng.gammavariate(1.0, 1.0) for _ in range(dim)]
        total = sum(raw) or 1.0
        rows.append([x / total for x in raw])
    return rows


def normalize(items: list[dict]) -> list[dict]:
    stats = {}
    for feat in FEATURES:
        vals = [float(item[feat]) for item in items]
        stats[feat] = (min(vals), max(vals))
    out = []
    for item in items:
        row = dict(item)
        for feat in FEATURES:
            lo, hi = stats[feat]
            row[feat + "_norm"] = 0.0 if hi == lo else (float(item[feat]) - lo) / (hi - lo) * 5.0
        out.append(row)
    return out


def weighted_score(item: dict, weights: list[float]) -> float:
    return sum(weights[i] * float(item[FEATURES[i] + "_norm"]) for i in range(len(FEATURES)))


def select_top(items: list[dict], weights: list[float], keep_ratio: float) -> list[dict]:
    ranked = sorted(items, key=lambda row: weighted_score(row, weights), reverse=True)
    k = max(1, int(math.ceil(len(ranked) * keep_ratio)))
    chosen = []
    for row in ranked[:k]:
        item = dict(row)
        item["meta_score"] = weighted_score(row, weights)
        chosen.append(item)
    return chosen


def ridge(xs: list[list[float]], ys: list[float], lam: float = 1e-3) -> list[float]:
    dim = len(xs[0]) + 1
    xtx = [[0.0] * dim for _ in range(dim)]
    xty = [0.0] * dim
    for x, y in zip(xs, ys):
        row = [1.0] + x
        for i in range(dim):
            xty[i] += row[i] * y
            for j in range(dim):
                xtx[i][j] += row[i] * row[j]
    for i in range(dim):
        xtx[i][i] += lam
    # Gaussian elimination
    aug = [xtx[i] + [xty[i]] for i in range(dim)]
    for col in range(dim):
        pivot = max(range(col, dim), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col] or 1e-12
        for j in range(col, dim + 1):
            aug[col][j] /= div
        for r in range(dim):
            if r == col:
                continue
            factor = aug[r][col]
            for j in range(col, dim + 1):
                aug[r][j] -= factor * aug[col][j]
    return [aug[i][dim] for i in range(dim)]


def predict(coef: list[float], weights: list[float]) -> float:
    return coef[0] + sum(c * w for c, w in zip(coef[1:], weights))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--print-llm-io", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    rng = random.Random(config.seed)
    stamp = datetime.now(timezone.utc).strftime("run-%Y%m%d-%H%M%S")
    run_dir = config.output_dir / stamp
    bind_run_output_dir(config, run_dir)
    setup_logging(config)
    client = make_client()
    prompts = {
        "professionalism": load_prompt(_PROJECT, "professionalism.txt"),
        "readability": load_prompt(_PROJECT, "readability.txt"),
        "reasoning": load_prompt(_PROJECT, "reason.txt"),
        "cleanliness": load_prompt(_PROJECT, "cleanliness.txt"),
        "fineweb_edu": load_prompt(_PROJECT, "fineweb_edu.txt"),
    }

    def llm(prompt: str, name: str) -> str:
        return chat(client, prompt, config.model, config.temperature, config.max_tokens, config.reasoning, args.print_llm_io, name)

    logger.info("=== Stage 1: Load ===")
    docs = load_jsonl(config.docs)
    write_jsonl(run_dir / "loaded_docs.jsonl", docs)
    logger.info("loaded %d docs", len(docs))

    logger.info("=== Stage 2: Quality scoring ===")
    scored = []
    labels = {
        "professionalism": "Professionalism",
        "readability": "Readability",
        "reasoning": "Reasoning",
        "cleanliness": "Overall Cleanliness",
        "fineweb_edu": "FineWeb-Edu",
    }
    for row in docs:
        item = dict(row)
        item.update(rule_features(row["content"]))
        for key, prompt in prompts.items():
            raw = llm(prompt.replace("[TEXT]", row["content"]), f"{key}:{row['id']}")
            item[key] = parse_score(raw, labels[key])
            item[key + "_raw"] = raw
        scored.append(item)
        logger.info(
            "score %s P=%.1f R=%.1f Re=%.1f C=%.1f",
            row["id"],
            item["professionalism"],
            item["readability"],
            item["reasoning"],
            item["cleanliness"],
        )
    write_jsonl(run_dir / "scored.jsonl", scored)
    normed = normalize(scored)

    logger.info("=== Stage 3: Dirichlet weights ===")
    weights = dirichlet(config.n_weights, len(FEATURES), rng)
    write_json(run_dir / "weights.json", {"weights": weights, "features": FEATURES})

    logger.info("=== Stage 4: Proxy subset selection ===")
    proxy_rows = []
    for idx, vec in enumerate(weights):
        chosen = select_top(normed, vec, config.keep_ratio)
        quality = sum(
            (float(row["professionalism"]) + float(row["readability"]) + float(row["reasoning"]) + float(row["cleanliness"])) / 4.0
            for row in chosen
        ) / len(chosen)
        loss = 5.0 - quality
        proxy_rows.append({"index": idx, "weights": vec, "selected_ids": [row["id"] for row in chosen], "proxy_loss": loss})
        logger.info("proxy %d ids=%s loss=%.3f", idx, [row["id"] for row in chosen], loss)
    write_jsonl(run_dir / "proxy_runs.jsonl", proxy_rows)

    logger.info("=== Stage 5: Regression ===")
    coef = ridge([row["weights"] for row in proxy_rows], [row["proxy_loss"] for row in proxy_rows])
    write_json(run_dir / "regressor.json", {"coef": coef, "features": FEATURES})
    logger.info("ridge intercept=%.4f", coef[0])

    logger.info("=== Stage 6: Optimal weight search ===")
    candidates = dirichlet(config.search_samples, len(FEATURES), rng)
    ranked = sorted(((predict(coef, vec), vec) for vec in candidates), key=lambda item: item[0])
    best = ranked[:8]
    optimal = [sum(vec[i] for _, vec in best) / len(best) for i in range(len(FEATURES))]
    total = sum(optimal) or 1.0
    optimal = [x / total for x in optimal]
    write_json(run_dir / "optimal_weights.json", {"weights": optimal, "features": FEATURES, "pred_loss": ranked[0][0]})
    logger.info("optimal %s", [round(x, 3) for x in optimal])

    logger.info("=== Stage 7: Final selection ===")
    final = select_top(normed, optimal, config.keep_ratio)
    write_jsonl(run_dir / "final.jsonl", [{"id": row["id"], "content": row["content"], "meta_score": row["meta_score"]} for row in final])
    write_json(
        run_dir / "run_summary.json",
        {
            "docs": len(docs),
            "n_weights": len(weights),
            "final": len(final),
            "optimal_weights": optimal,
            "model": config.model,
            "artifacts": [
                "loaded_docs.jsonl",
                "scored.jsonl",
                "weights.json",
                "proxy_runs.jsonl",
                "regressor.json",
                "optimal_weights.json",
                "final.jsonl",
            ],
        },
    )
    logger.info("done final=%d run_dir=%s", len(final), run_dir)


if __name__ == "__main__":
    main()
