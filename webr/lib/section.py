"""Webpage section truncation (repo ``utils.section``)."""

from __future__ import annotations

import random


def _adaptive_normal_sample(n: int, rng: random.Random) -> int:
    """Gaussian sample clipped to [1, n], matching repo ``adaptive_normal_sampling``."""
    mean = n // 2
    std_dev = max(n // 4, 1)
    sample = rng.gauss(mean, std_dev)
    clipped = min(max(sample, 1.0), float(n))
    return int(round(clipped))


def section_webpage(
    webpage: str,
    *,
    sample_method: str = "uniform",
    rng: random.Random,
) -> str:
    """Take a prefix of ``\\n\\n``-split sections (or keep all).

    Uniform: with probability 0.5 keep all sections; else sample k in [1, n]
    and return the first k sections joined by blank lines.
    """
    parts = [chunk.lstrip("#").strip() for chunk in webpage.split("\n\n")]
    parts = [p for p in parts if p]
    n_section = len(parts)
    if n_section <= 1:
        return webpage.strip()

    if sample_method == "uniform":
        if rng.random() > 0.5:
            select_n = rng.randrange(1, n_section + 1)
        else:
            select_n = n_section
    elif sample_method == "gaussian":
        select_n = _adaptive_normal_sample(n_section, rng)
        select_n = max(1, min(select_n, n_section))
    else:
        raise ValueError(
            f"Unsupported sample method '{sample_method}'. "
            "Choose 'uniform' or 'gaussian'."
        )

    return "\n\n".join(parts[:select_n])


def assign_categories(n_docs: int) -> list[str]:
    """Assign WI/WR categories using repo sixths: 2+2+1+1.

    If ``n_docs`` is not divisible by 6, remainders are assigned left-to-right
    in the same category order (WI_all, WI_part, WR_all, WR_part).
    """
    if n_docs <= 0:
        return []
    # Prefer exact sixths when possible; otherwise proportional floors + remainder.
    base = n_docs // 6
    rem = n_docs % 6
    counts = {
        "WI_all": base * 2,
        "WI_part": base * 2,
        "WR_all": base,
        "WR_part": base,
    }
    # Distribute remainder to preserve ~2:1 WI:WR and ~50% part.
    rem_order = ("WI_all", "WI_part", "WR_all", "WR_part", "WI_all", "WI_part")
    for i in range(rem):
        counts[rem_order[i]] += 1

    categories: list[str] = []
    for name in ("WI_all", "WI_part", "WR_all", "WR_part"):
        categories.extend([name] * counts[name])
    if len(categories) != n_docs:
        # Defensive: should not happen.
        while len(categories) < n_docs:
            categories.append("WI_all")
        categories = categories[:n_docs]
    return categories


def choose_request_word(category: str, rng: random.Random) -> str:
    if category.startswith("WI"):
        return rng.choice(["request", "instruction"])
    return rng.choice(["request", "question", "instruction"])


def choose_len_limit(rng: random.Random) -> int:
    return rng.choice([50, 100, 150, 200])


def is_wi_category(category: str) -> bool:
    return category.startswith("WI")


def is_wr_category(category: str) -> bool:
    return category.startswith("WR")
