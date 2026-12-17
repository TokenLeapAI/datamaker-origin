"""Prior estimation + mu/sigma scoring (paper eqs + upstream s2_prior.py)."""
from __future__ import annotations
import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

@dataclass
class DocScore:
    doc_id: str
    n_tokens: int
    mu: float
    sigma: float
    tokens: List[str]

def estimate_priors(tokenized_docs: Sequence[Sequence[str]], mode: str = "tf") -> Dict[str, float]:
    tf: Counter = Counter()
    df: Counter = Counter()
    for toks in tokenized_docs:
        tf.update(toks)
        df.update(set(toks))
    if mode == "tf":
        total = float(sum(tf.values())) or 1.0
        return {t: c / total for t, c in tf.items()}
    if mode == "tfdf":
        # upstream s2_prior.py uses tf * df normalized (their default scoring prior)
        scores = {t: float(tf[t]) * float(df[t]) for t in tf}
        total = float(sum(scores.values())) or 1.0
        return {t: v / total for t, v in scores.items()}
    raise ValueError(f"unknown prior_mode: {mode}")

def score_document(doc_id: str, tokens: Sequence[str], prior: Dict[str, float], eps: float = 1e-12) -> DocScore:
    if not tokens:
        return DocScore(doc_id=doc_id, n_tokens=0, mu=float("nan"), sigma=float("nan"), tokens=[])
    probs = [max(prior.get(t, eps), eps) for t in tokens]
    mu = sum(math.log(p) for p in probs) / len(probs)
    # upstream scales probs*1000 before std; keep same relative geometry
    scaled = [p * 1000.0 for p in probs]
    mean_s = sum(scaled) / len(scaled)
    var = sum((x - mean_s) ** 2 for x in scaled) / max(len(scaled) - 1, 1)
    sigma = math.sqrt(var)
    return DocScore(doc_id=doc_id, n_tokens=len(tokens), mu=mu, sigma=sigma, tokens=list(tokens))

def median(xs: List[float]) -> float:
    ys = sorted(xs)
    n = len(ys)
    if n == 0:
        return float("nan")
    if n % 2:
        return ys[n // 2]
    return 0.5 * (ys[n // 2 - 1] + ys[n // 2])

def rankdata(values: List[float]) -> List[float]:
    """Average ranks for ties; lower value -> lower rank (0-based style like argsort.argsort)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = 0.5 * (i + j)
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks

def select_by_median_band(means: List[float], stds: List[float], retain_ratio: float) -> List[bool]:
    """Upstream s3_prior_filter: keep intersection of middle bands on mu/sigma ranks.

    Searches band half-width r so that retained fraction is just above retain_ratio.
    """
    n = len(means)
    if n == 0:
        return []
    means_rank = rankdata(means)
    stds_rank = rankdata(stds)
    target = retain_ratio
    # coarse then fine search mirroring notebook
    best_mask = [True] * n
    r = 0.0
    found = False
    for i in range(1, 8):
        p = 1 / (10 ** i)
        for ii in range(10):
            r_tmp = r + (p * ii)
            low = n * (0.5 - r_tmp)
            high = n * (0.5 + r_tmp)
            means_sel = [(low < mr < high) for mr in means_rank]
            stds_sel = [(low < sr < high) for sr in stds_rank]
            merged = [a and b for a, b in zip(means_sel, stds_sel)]
            rate = sum(merged) / n
            if rate > target:
                # step back one like notebook when crossing
                r_back = r + (p * max(ii - 1, 0))
                low = n * (0.5 - r_back)
                high = n * (0.5 + r_back)
                means_sel = [(low < mr < high) for mr in means_rank]
                stds_sel = [(low < sr < high) for sr in stds_rank]
                best_mask = [a and b for a, b in zip(means_sel, stds_sel)]
                r = r_back
                found = True
                break
        if found and i >= 3:
            # continue refining a couple digits then stop
            pass
        if found and i >= 5:
            break
    # fallback: keep closest-to-median by combined delta
    if sum(best_mask) == 0:
        m_mu = median(means)
        m_sg = median(stds)
        deltas = [abs(mu - m_mu) + abs(sg - m_sg) for mu, sg in zip(means, stds)]
        keep_n = max(1, int(round(n * target)))
        idx = sorted(range(n), key=lambda i: deltas[i])[:keep_n]
        best_mask = [i in set(idx) for i in range(n)]
    return best_mask
