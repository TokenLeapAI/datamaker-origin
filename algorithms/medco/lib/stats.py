"""EHR pair-level evidence: co-occurrence, transitions, PMI, chi-square."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from itertools import combinations
from typing import Iterable


def chi2_pvalue_2x2(n11: int, n1: int, n_1: int, n: int) -> float:
    """Pearson chi-square p-value for a 2x2 table with 1 degree of freedom."""
    if n <= 0:
        return 1.0
    n10 = n1 - n11
    n01 = n_1 - n11
    n00 = n - n11 - n10 - n01
    if min(n10, n01, n00, n11) < 0:
        return 1.0
    row1, row0 = n11 + n10, n01 + n00
    col1, col0 = n11 + n01, n10 + n00
    if min(row1, row0, col1, col0) == 0:
        return 1.0
    chi2 = (n * (n11 * n00 - n10 * n01) ** 2) / (row1 * row0 * col1 * col0)
    if chi2 <= 0:
        return 1.0
    return math.erfc(math.sqrt(chi2 / 2.0))


def _pmi(joint: int, src: int, tgt: int, total: int) -> float | None:
    if joint <= 0 or src <= 0 or tgt <= 0 or total <= 0:
        return None
    return math.log2((joint * total) / (src * tgt))


def _smoothed_p(joint: int, src: int, vocab: int, alpha: float) -> float | None:
    if src <= 0:
        return None
    return (joint + alpha) / (src + alpha * vocab)


def extract_pair_stats(visits: list[dict], codes: list[dict], alpha: float) -> tuple[list[dict], list[dict]]:
    catalog = {row["id"]: row for row in codes}
    by_patient: dict[str, list[dict]] = defaultdict(list)
    for visit in visits:
        cleaned = dict(visit)
        cleaned["codes"] = sorted({c for c in visit.get("codes", []) if c in catalog})
        by_patient[str(visit["patient_id"])].append(cleaned)
    ordered_visits: list[dict] = []
    for patient_id in sorted(by_patient):
        seq = sorted(by_patient[patient_id], key=lambda row: int(row.get("visit_index", 0)))
        ordered_visits.extend(seq)

    vocab = sorted(catalog)
    n_codes = max(len(vocab), 1)
    n_visits = len(ordered_visits)
    visit_count = Counter()
    co_count = Counter()
    for visit in ordered_visits:
        present = visit["codes"]
        for code in present:
            visit_count[code] += 1
        for a, b in combinations(present, 2):
            co_count[(a, b)] += 1
            co_count[(b, a)] += 1

    trans_count = Counter()
    source_count = Counter()
    target_count = Counter()
    n_trans = 0
    for patient_id in sorted(by_patient):
        seq = sorted(by_patient[patient_id], key=lambda row: int(row.get("visit_index", 0)))
        for prev, nxt in zip(seq, seq[1:]):
            n_trans += 1
            for src in prev["codes"]:
                source_count[src] += 1
                for tgt in nxt["codes"]:
                    trans_count[(src, tgt)] += 1
                    target_count[tgt] += 1

    marginals = []
    for code in vocab:
        meta = catalog[code]
        p_code = (visit_count[code] / n_visits) if n_visits else 0.0
        marginals.append({
            "id": code,
            "type": meta["type"],
            "name": meta.get("name", code),
            "parent_id": meta.get("parent_id", ""),
            "parent_name": meta.get("parent_name", ""),
            "visit_count": visit_count[code],
            "p_code": p_code,
        })

    pairs = []
    for i, code1 in enumerate(vocab):
        for code2 in vocab[i + 1 :]:
            rec = {
                "code1": code1,
                "code2": code2,
                "type1": catalog[code1]["type"],
                "type2": catalog[code2]["type"],
                "n_visits": n_visits,
                "n_trans": n_trans,
                "n_codes": n_codes,
            }
            rec.update(_directed_block(
                prefix_co="12",
                joint=co_count[(code1, code2)],
                src=visit_count[code1],
                tgt=visit_count[code2],
                total=n_visits,
                vocab=n_codes,
                alpha=alpha,
                kind="co",
            ))
            rec.update(_directed_block(
                prefix_co="21",
                joint=co_count[(code2, code1)],
                src=visit_count[code2],
                tgt=visit_count[code1],
                total=n_visits,
                vocab=n_codes,
                alpha=alpha,
                kind="co",
            ))
            rec.update(_directed_block(
                prefix_co="12",
                joint=trans_count[(code1, code2)],
                src=source_count[code1],
                tgt=target_count[code2],
                total=n_trans,
                vocab=n_codes,
                alpha=alpha,
                kind="temp",
            ))
            rec.update(_directed_block(
                prefix_co="21",
                joint=trans_count[(code2, code1)],
                src=source_count[code2],
                tgt=target_count[code1],
                total=n_trans,
                vocab=n_codes,
                alpha=alpha,
                kind="temp",
            ))
            rec["p_code1"] = visit_count[code1] / n_visits if n_visits else 0.0
            rec["p_code2"] = visit_count[code2] / n_visits if n_visits else 0.0
            pairs.append(rec)
    return pairs, marginals


def _directed_block(*, prefix_co: str, joint: int, src: int, tgt: int, total: int, vocab: int, alpha: float, kind: str) -> dict:
    pmi = _pmi(joint, src, tgt, total)
    p_cond = _smoothed_p(joint, src, vocab, alpha)
    p_value = chi2_pvalue_2x2(joint, src, tgt, total) if total else 1.0
    if kind == "co":
        return {
            f"co_count_{prefix_co}": joint,
            f"P_co_{prefix_co}": p_cond,
            f"PMI_{prefix_co}": pmi,
            f"p_co_{prefix_co}": p_value,
            f"support_p_co_{prefix_co}": src,
            f"support_pmi_co_{prefix_co}": joint,
        }
    return {
        f"temp_count_{prefix_co}": joint,
        f"P_temp_{prefix_co}": p_cond,
        f"tPMI_{prefix_co}": pmi,
        f"p_temp_{prefix_co}": p_value,
        f"support_p_temp_{prefix_co}": src,
        f"support_pmi_temp_{prefix_co}": joint,
    }


def pair_passes(row: dict, *, min_support: int, max_p_value: float, min_pmi: float) -> tuple[bool, str]:
    checks: Iterable[tuple[str, int, float | None, float]] = (
        ("co12", row["support_pmi_co_12"], row["PMI_12"], row["p_co_12"]),
        ("co21", row["support_pmi_co_21"], row["PMI_21"], row["p_co_21"]),
        ("temp12", row["support_pmi_temp_12"], row["tPMI_12"], row["p_temp_12"]),
        ("temp21", row["support_pmi_temp_21"], row["tPMI_21"], row["p_temp_21"]),
    )
    reasons = []
    for name, support, pmi, p_value in checks:
        if support < min_support:
            reasons.append(f"{name}:support<{min_support}")
            continue
        if pmi is None or pmi < min_pmi:
            reasons.append(f"{name}:pmi")
            continue
        if p_value > max_p_value:
            reasons.append(f"{name}:p")
            continue
        return True, name
    return False, ";".join(reasons) or "no_signal"
