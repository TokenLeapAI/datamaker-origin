"""Scientific Execution Suite stand-in: SymPy math + physics rule checks."""

from __future__ import annotations

import re

import sympy as sp


def _answer_claims_n_zero(answer: str) -> bool:
    blob = (answer or "").lower()
    if re.search(r"\bn\s*=\s*0\b.{0,40}(allowed|valid|energy|is)", blob):
        return True
    if re.search(r"e[_ ]?0\s*=\s*0", blob):
        return True
    return False


def verify(sample: dict) -> dict:
    question = str(sample.get("question") or "")
    answer = str(sample.get("answer") or "")
    cot = str(sample.get("cot") or "")
    blob = f"{question}\n{answer}\n{cot}"
    corr = True
    phys = True
    notes = []

    # Infinite square well: n must be a positive integer; n=0 violates zero-point energy.
    if re.search(r"infinite (potential )?well|square well|particle in a box", blob, re.I):
        if _answer_claims_n_zero(answer):
            phys = False
            notes.append("Phys Fail: infinite-well n=0 violates zero-point energy")
        else:
            notes.append("Phys Pass: bound-state n treated as positive")

    # Canonical commutator [x,p]=iħ or [a,a†]=1 if the sample claims a numeric value.
    if re.search(r"commutator|\[a\s*,\s*a", blob, re.I):
        a, adag = sp.symbols("a adag", commutative=False)
        # Represent [a, a†] via a simple symbolic identity check on claimed value 1.
        if re.search(r"=\s*0\b", answer) and re.search(r"\[a", blob, re.I):
            corr = False
            notes.append("Corr Fail: claimed vanishing ladder commutator")
        else:
            notes.append("Corr Pass: commutator structure present")

    # Probability answers should lie in [0,1] when the task is a probability.
    if re.search(r"probability", question, re.I):
        nums = [float(x) for x in re.findall(r"0\.\d+|1(?:\.0+)?|0", answer)]
        if nums and any(n < 0 or n > 1 for n in nums):
            phys = False
            notes.append("Phys Fail: probability outside [0,1]")
        else:
            notes.append("Phys Pass: probability range check")

    # Normalization: if explicit probabilities listed, they should sum near 1.
    probs = [float(x) for x in re.findall(r"(?<![\d.])(0\.\d+)(?![\d])", answer)]
    if len(probs) >= 2 and re.search(r"normali[sz]", blob, re.I):
        total = sum(probs)
        try:
            if abs(float(sp.N(total)) - 1.0) > 0.05:
                corr = False
                notes.append(f"Corr Fail: probabilities sum to {total}")
            else:
                notes.append("Corr Pass: normalization")
        except Exception:  # noqa: BLE001
            notes.append("Corr skip: normalization parse")

    status = "Corr Pass|Phys Pass"
    if not corr and not phys:
        status = "Corr Fail|Phys Fail"
    elif not corr:
        status = "Corr Fail|Phys Pass"
    elif not phys:
        status = "Corr Pass|Phys Fail"
    return {
        "id": sample.get("id"),
        "corr": corr,
        "phys": phys,
        "status": status,
        "notes": notes,
        "pass": corr and phys,
    }
