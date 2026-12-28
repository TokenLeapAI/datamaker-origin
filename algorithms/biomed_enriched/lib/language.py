from __future__ import annotations

import re

FRENCH = {
    "le", "la", "les", "des", "une", "dans", "pour", "avec", "est", "sont", "cette", "chez", "patients", "étude",
}
ENGLISH = {"the", "and", "of", "with", "patients", "study", "was", "were", "this", "from"}


def detect_language(text: str) -> str:
    tokens = [tok.lower() for tok in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ']+", text or "")]
    fr = sum(tok in FRENCH for tok in tokens)
    en = sum(tok in ENGLISH for tok in tokens)
    if fr > en and fr >= 2:
        return "fr"
    return "en"
